"""FP32 and static INT8 predictions for the 128px bank (unpruned) and its pruned variants. CPU only.

INT8 follows the earlier PC precision recipe (pc_tests/model_pipeline/experiments/run_precision_experiments.py):
ONNX export, quant_pre_process, ONNX Runtime quantize_static in QDQ format, per-channel signed symmetric
INT8 weights and activations, MinMax calibration on 1,024 classifier_train images, Conv/Gemm/MatMul,
evaluated with the ONNX Runtime CPU execution provider.

Writes <out>/<model>__<precision>__<set>.npz (logits float16; reruns skip finished files, so --include-test
later adds only the test files) and, at the end, one bank file per
set in the same layout as bank_strengths (logits (K,N,100), labels, role, names):
  dev   = classifier_validation (role 0), router_train (role 0) and router_calibration (role 1)
  test  = official 10k (role 2), only with --include-test.
Usage (repo root):  python hpc/quantize_imagenet128.py BASE DATA PRUNED_DIR OUT [--levels 10 20 30] [--include-test]
"""
import argparse
import os
import random
from pathlib import Path

import numpy as np
import torch
from torchvision.datasets import CIFAR100

from hpc.clean_protocol import file_hash, validate_split, write_json
from hpc.imagenet128_bank import (DEV_ROLES, FINETUNE_BATCH, ORDER, SIZE, bank_context, load_bank_model,
                                  load_json, require, transforms)


def stack(dataset, indices):
    return torch.stack([dataset[i][0] for i in indices]).numpy()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("base", "data", "pruned", "out"):
        parser.add_argument(arg, type=Path)
    parser.add_argument("--levels", type=int, nargs="*", default=[10, 20, 30])
    parser.add_argument("--include-test", action="store_true")
    parser.add_argument("--calibration-size", type=int, default=1024)
    args = parser.parse_args()
    require(os.environ.get("SLURM_JOB_ID"), "Run on a Slurm allocation, not a login node")
    import onnx
    import onnxruntime as ort
    from onnxruntime.quantization import CalibrationMethod, QuantFormat, QuantType, quantize_static
    from onnxruntime.quantization.shape_inference import quant_pre_process
    from pc_tests.model_pipeline.experiments.run_precision_experiments import CalibrationReader

    import inspect
    from onnxruntime.quantization.calibrate import MinMaxCalibrater

    def collect_data(self, data_reader):
        """MinMax collection that folds each chunk of batches into the running min/max before clearing it.
        onnxruntime 1.20 clears chunks without folding them (and then raises 'No data is collected');
        this gives the same ranges as collecting all batches at once, with bounded memory."""
        while True:
            inputs = data_reader.get_next()
            if not inputs:
                break
            self.intermediate_outputs.append(self.infer_session.run(None, inputs))
            if self.max_intermediate_outputs and len(self.intermediate_outputs) >= self.max_intermediate_outputs:
                self.compute_data()
                self.clear_collected_data()
        if self.intermediate_outputs:
            self.compute_data()
        require(self.calibrate_tensors_range is not None, "No calibration data collected")
        self.clear_collected_data()

    MinMaxCalibrater.collect_data = collect_data
    # onnxruntime < 1.21 has no calibration_providers argument; it calibrates on CPU by default.
    cal_kw = ({"calibration_providers": ["CPUExecutionProvider"]}
              if "calibration_providers" in inspect.signature(quantize_static).parameters else {})
    threads = int(os.environ.get("SLURM_CPUS_PER_TASK", "8"))
    torch.set_num_threads(threads)
    context = bank_context(args.base)
    scratch, _, split = context
    _, eval_tf = transforms(scratch)
    train = CIFAR100(args.data, train=True, transform=eval_tf, download=False)
    validate_split(split, train.targets)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "onnx").mkdir(exist_ok=True)

    # Calibration: training-only images, as in the PC recipe (there: 1,024 of the old 45k train split).
    cal_idx = list(split["indices"]["classifier_train"])
    random.Random(42).shuffle(cal_idx)
    cal_idx = cal_idx[:args.calibration_size]
    calibration = stack(train, cal_idx)
    sets = {}
    parts = [split["indices"][r] for r in DEV_ROLES]
    idx = [i for p in parts for i in p]
    role = np.concatenate([np.full(len(p), 0 if k < 2 else 1) for k, p in enumerate(parts)])
    sets["dev"] = (stack(train, idx), np.asarray(train.targets)[idx], role)
    if args.include_test:
        test = CIFAR100(args.data, train=False, transform=eval_tf, download=False)
        require(len(test) == 10000, "Unexpected test set")
        sets["test"] = (stack(test, range(10000)), np.asarray(test.targets), np.full(10000, 2))
    print(f"data ready: calibration {calibration.shape}, " +
          ", ".join(f"{k} {v[0].shape}" for k, v in sets.items()), flush=True)

    def sources():
        for arch in ORDER:
            yield arch, 0
            if arch in FINETUNE_BATCH:
                for level in args.levels:
                    yield arch, level

    def load(arch, level):
        if level == 0:
            model, receipt = load_bank_model(args.base, arch, context)
            return model, receipt
        folder = args.pruned / f"{arch}__p{level}"
        result = load_json(folder / "result.json")
        require(result["status"] == "complete" and result["split_sha256"] == split["sha256"],
                f"Incomplete or mismatched pruning run: {folder}")
        require(file_hash(folder / "best.pth") == result["selected_checkpoint_sha256"], f"Hash mismatch: {folder}")
        model = torch.load(folder / "best.pth", map_location="cpu", weights_only=False).eval()
        return model, dict(checkpoint=str(folder / "best.pth"), checkpoint_sha256=result["selected_checkpoint_sha256"],
                           best_validation_accuracy=result["best_validation_accuracy"],
                           parameter_reduction_percent=result["complexity"]["parameter_reduction_percent"],
                           mac_reduction_percent=result["complexity"]["mac_reduction_percent"])

    manifest = []
    for arch, level in sources():
        if level and not (args.pruned / f"{arch}__p{level}" / "result.json").is_file():
            print(f"skip {arch} p{level}: no completed pruning run", flush=True)
            continue
        stem = f"{arch}__p{level}"
        model, receipt = load(arch, level)
        onnx_path = args.out / "onnx" / f"{stem}.onnx"
        prepared, qdq = onnx_path.with_suffix(".prep.onnx"), onnx_path.with_suffix(".int8.onnx")
        npz = lambda prec, name: args.out / f"{stem}__{prec}__{name}.npz"
        todo = [(p, n) for p in ("fp32", "int8") for n in sets if not npz(p, n).is_file()]
        if todo:
            if not qdq.is_file():
                with torch.no_grad():
                    torch.onnx.export(model, torch.zeros(1, 3, SIZE, SIZE), str(onnx_path), input_names=["input"],
                                      output_names=["logits"], opset_version=17, dynamo=False,
                                      dynamic_axes={"input": {0: "batch"}, "logits": {0: "batch"}})
                quant_pre_process(str(onnx_path), str(prepared), skip_optimization=True, skip_symbolic_shape=True)
                quantize_static(str(prepared), str(qdq) + ".tmp", CalibrationReader(calibration, "input"),
                                quant_format=QuantFormat.QDQ, per_channel=True,
                                activation_type=QuantType.QInt8, weight_type=QuantType.QInt8,
                                op_types_to_quantize=["Conv", "Gemm", "MatMul"],
                                calibrate_method=CalibrationMethod.MinMax,
                                **cal_kw,
                                extra_options={"ActivationSymmetric": True, "WeightSymmetric": True,
                                               # Bounds memory only; min/max ranges are unchanged.
                                               "CalibMaxIntermediateOutputs": 8})
                os.replace(str(qdq) + ".tmp", qdq)
            graph = onnx.load(str(qdq), load_external_data=False)
            require(any(t.data_type == onnx.TensorProto.INT8 for t in graph.graph.initializer)
                    and any(n.op_type == "QuantizeLinear" for n in graph.graph.node), f"No INT8 QDQ graph: {stem}")
            del graph
            opts = ort.SessionOptions()
            opts.intra_op_num_threads = threads
            session = ort.InferenceSession(str(qdq), opts, providers=["CPUExecutionProvider"])
            for prec, name in todo:
                x, y, _ = sets[name]
                rows = []
                for s in range(0, len(y), 250):
                    if prec == "fp32":
                        with torch.inference_mode():
                            rows.append(model(torch.from_numpy(x[s:s + 250])).numpy())
                    else:
                        rows.append(session.run(None, {"input": x[s:s + 250]})[0])
                out = np.concatenate(rows)
                require(out.shape == (len(y), 100) and np.isfinite(out).all(), f"Bad output {stem} {prec}")
                tmp = npz(prec, name).with_suffix(".tmp.npz")
                np.savez(tmp, logits=out.astype(np.float16))
                os.replace(tmp, npz(prec, name))
            del session
        accs = {}
        for prec in ("fp32", "int8"):
            for name, (x, y, r) in sets.items():
                z = np.load(npz(prec, name))["logits"]
                for rid, rname in ((0, "dev_val+rt"), (1, "cal2k"), (2, "test")):
                    m = r == rid
                    if m.any():
                        accs[f"{prec}_{rname}"] = round(100 * float((z[m].argmax(1) == y[m]).mean()), 2)
        row = dict(name=stem, architecture=arch, level=level, **receipt, accuracy=accs,
                   int8_onnx=str(qdq), int8_onnx_sha256=file_hash(qdq) if qdq.is_file() else None)
        manifest.append(row)
        print(row["name"], accs, flush=True)
        write_json(args.out / "manifest.json", dict(calibration_indices_head=cal_idx[:8], calibration_size=len(cal_idx),
                                                    split_sha256=split["sha256"], include_test=args.include_test,
                                                    onnxruntime=ort.__version__, onnx=onnx.__version__,
                                                    models=manifest))
        del model

    names = [f"{m['name']}__{p}" for m in manifest for p in ("fp32", "int8")]
    for name, (x, y, r) in sets.items():
        logits = np.stack([np.load(args.out / f"{n}__{name}.npz")["logits"] for n in names])
        np.savez(args.out / f"bankq_{name}.npz", logits=logits, labels=y, role=r, names=np.array(names))
    print("done", args.out, len(names), "variants", flush=True)


if __name__ == "__main__":
    main()
