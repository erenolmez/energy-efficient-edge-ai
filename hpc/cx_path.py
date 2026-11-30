"""A40 execution-path check for the shared-trunk / branch design, BEFORE claiming any routed saving.

Builds TensorRT FP16 engines (static profiles 1/8/16/32/64/128 + dynamic) for the MNv3-L trunk (outputs the
feature map and gate logits) and for one branch (feature map -> logits); timing does not depend on the weights, so a
branch engine is built once per distinct branch set (K engines, from a trained system's best.pt when --system is given,
else K copies of the verified MNv3-L). Fixed ResNet101 and MNv3-L use the stage A engines (hash-checked).

Paths timed at each B in 8..128 on the same pinned uint8 calibration batches (pipeline level: H2D, GPU resize,
model(s), class-ID readback), NVML energy, median over repeats:
  fixed-R101, fixed-MNv3-L          stage A engines
  trunk+branch0                     trunk + one fixed branch (the floor of any routed path)
  dispatch-<pattern>                trunk -> gate -> host sync -> per-branch gather, pad to the next static profile,
                                    branch, scatter. Assignment patterns replay fixed per-image assignments:
                                    one (100% one branch), conc (70/10/10/10), two (50/50), even (25 each)
  masked                            trunk + all K branches on the whole batch, select on the device (no host sync)
  per-request                       trunk -> mean gate -> host sync -> one branch on the whole batch
Writes <out>/path.json and path.md. Paper bound for comparison: trunk(B) + k x branch(B) when every branch is padded.
"""
from __future__ import annotations

import argparse
import inspect
import json
from pathlib import Path
import time

import numpy as np

from hpc import cx_common as C

PROBES = (1, 8, 16, 32, 64, 128)
PATTERNS = {"one": (1.0, 0, 0, 0), "conc": (0.7, 0.1, 0.1, 0.1), "two": (0.5, 0.5, 0, 0), "even": (0.25,) * 4}


def make_assign(b, shares, K, rng):
    """b per-image branch ids with the given shares (rounded, at least one image per used branch, remainder to
    branch 0), shuffled; ids mod K."""
    sh = np.asarray(shares, float)
    counts = np.where(sh > 0, np.maximum(1, np.round(sh * b)), 0).astype(int)
    counts[0] += b - counts.sum()
    return rng.permutation(np.repeat(np.arange(len(shares)), counts)) % K


def build_engine(trt, logger, onnx_path, input_name, inner_shape, profiles, workspace_mib=2048):
    builder = trt.Builder(logger)
    flags = 0
    if hasattr(trt.NetworkDefinitionCreationFlag, "EXPLICIT_BATCH") and int(trt.__version__.split(".")[0]) < 10:
        flags = 1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH)
    network = builder.create_network(flags)
    parser = trt.OnnxParser(network, logger)
    C.require(parser.parse(Path(onnx_path).read_bytes()),
              "\n".join(str(parser.get_error(i)) for i in range(parser.num_errors)))
    config = builder.create_builder_config()
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, workspace_mib << 20)
    config.clear_flag(trt.BuilderFlag.TF32)
    config.set_flag(trt.BuilderFlag.FP16)
    for lo, opt, hi in profiles:
        p = builder.create_optimization_profile()
        p.set_shape(input_name, (lo, *inner_shape), (opt, *inner_shape), (hi, *inner_shape))
        config.add_optimization_profile(p)
    blob = builder.build_serialized_network(network, config)
    C.require(blob is not None, f"TensorRT build failed: {onnx_path}")
    return bytes(blob)


class Engine:
    """Deserialized engine, one execution context per profile, FP32 input, any number of FP32 outputs."""

    def __init__(self, trt, logger, blob, profiles, stream, max_batch=C.MAX_BATCH):
        import torch
        self.torch, self.trt = torch, trt
        self.runtime = trt.Runtime(logger)
        self.engine = self.runtime.deserialize_cuda_engine(blob)
        C.require(self.engine is not None, "Engine deserialization failed")
        io = [self.engine.get_tensor_name(i) for i in range(self.engine.num_io_tensors)]
        self.inp = next(n for n in io if self.engine.get_tensor_mode(n) == trt.TensorIOMode.INPUT)
        self.outs = [n for n in io if self.engine.get_tensor_mode(n) == trt.TensorIOMode.OUTPUT]
        self.inner = tuple(self.engine.get_tensor_shape(self.inp))[1:]
        self.buf = {n: torch.empty((max_batch, *tuple(self.engine.get_tensor_shape(n))[1:]), device="cuda")
                    for n in self.outs}
        alloc = getattr(trt, "ExecutionContextAllocationStrategy", None)
        self.ctx, self.shape = {}, {}
        for k, (lo, _, hi) in enumerate(profiles):
            ctx = (self.engine.create_execution_context(alloc.ON_PROFILE_CHANGE)
                   if alloc is not None and hasattr(alloc, "ON_PROFILE_CHANGE") else self.engine.create_execution_context())
            C.require(ctx.set_optimization_profile_async(k, stream.cuda_stream), "profile select failed")
            for n in self.outs:
                ctx.set_tensor_address(n, self.buf[n].data_ptr())
            self.ctx[lo if lo == hi else "dynamic"] = ctx
            self.shape[id(ctx)] = None
        stream.synchronize()

    def __call__(self, x):
        n = x.shape[0]
        ctx = self.ctx.get(n, self.ctx["dynamic"])
        if self.shape[id(ctx)] != n:
            C.require(ctx.set_input_shape(self.inp, (n, *self.inner)), "input shape rejected")
            self.shape[id(ctx)] = n
        ctx.set_tensor_address(self.inp, x.data_ptr())
        C.require(ctx.execute_async_v3(self.torch.cuda.current_stream().cuda_stream), "TensorRT execution failed")
        outs = [self.buf[k][:n] for k in self.outs]
        return outs[0] if len(outs) == 1 else outs


def run(args):
    import torch
    import tensorrt as trt
    import pynvml
    from hpc.a40_engines import match_device
    from hpc.cx_train import build
    gpu = C.check_env()
    C.require("A40" in gpu or args.allow_other_gpu, f"Expected an A40, got {gpu}")
    out = args.output
    C.require(not (out / "path.json").exists(), f"{out}/path.json exists")
    (out / "engines").mkdir(parents=True, exist_ok=True)
    logger = trt.Logger(trt.Logger.WARNING)
    stream = torch.cuda.Stream()
    profiles = [(b, b, b) for b in PROBES] + [(1, 32, C.MAX_BATCH)]
    # ---- system (trained or K copies of the verified MNv3-L)
    if args.system:
        ck = torch.load(args.system / "best.pt", map_location="cpu", weights_only=False)
        K, split = ck["config"]["K"], ck["config"]["split"]
    else:
        K, split, ck = 4, 5, None
    models, receipts = C.load_bank(args.base, ["mobilenetv3_large"])
    sysm = build(models["mobilenetv3_large"], K, split).eval()
    if ck is not None:
        sysm.load_state_dict(ck["model"])

    class Trunk(torch.nn.Module):
        def __init__(self, s):
            super().__init__(); self.s = s

        def forward(self, x):
            return self.s.trunk_out(x)

    kw = dict(opset_version=17)
    if "dynamo" in inspect.signature(torch.onnx.export).parameters:
        kw["dynamo"] = False
    with torch.no_grad():
        fm = sysm.trunk(sysm.stem(torch.zeros(1, 3, C.SIZE, C.SIZE)))
    inner_f = tuple(fm.shape[1:])
    torch.onnx.export(Trunk(sysm), torch.zeros(1, 3, C.SIZE, C.SIZE), str(out / "engines/trunk.onnx"),
                      input_names=["input"], output_names=["feat", "gate"],
                      dynamic_axes={"input": {0: "b"}, "feat": {0: "b"}, "gate": {0: "b"}}, **kw)
    blobs = {"trunk": build_engine(trt, logger, out / "engines/trunk.onnx", "input", (3, C.SIZE, C.SIZE), profiles)}
    for k in range(K):
        p = out / f"engines/branch{k}.onnx"
        torch.onnx.export(sysm.branches[k], torch.zeros(1, *inner_f), str(p), input_names=["feat"],
                          output_names=["logits"], dynamic_axes={"feat": {0: "b"}, "logits": {0: "b"}}, **kw)
        blobs[f"branch{k}"] = build_engine(trt, logger, p, "feat", inner_f, profiles)
    for nm, b in blobs.items():
        (out / f"engines/{nm}_fp16.engine").write_bytes(b)
    stage = json.loads((args.stage_a / "engines.json").read_text())
    for nm in ("resnet101", "mobilenetv3_large"):
        m = next(e for e in stage["engines"] if e["model"] == nm)
        C.require(C.sha256(m["engine"]) == m["engine_sha256"], f"stage A engine changed: {nm}")
        blobs[nm] = (Path(m["engine"]).read_bytes(), [tuple(x) for x in m["profiles"]])
    E = {nm: (Engine(trt, logger, b[0], b[1], stream) if isinstance(b, tuple) else Engine(trt, logger, b, profiles, stream))
         for nm, b in blobs.items()}
    # ---- device energy
    props = torch.cuda.get_device_properties(0)
    pynvml.nvmlInit()
    devs = [(i, pynvml.nvmlDeviceGetUUID(h), pynvml.nvmlDeviceGetPciInfo(h).busId)
            for i in range(pynvml.nvmlDeviceGetCount()) for h in [pynvml.nvmlDeviceGetHandleByIndex(i)]]
    bus = None
    if all(hasattr(props, a) for a in ("pci_domain_id", "pci_bus_id", "pci_device_id")):
        bus = f"{props.pci_domain_id:08x}:{props.pci_bus_id:02x}:{props.pci_device_id:02x}.0"
    idx, _ = match_device(devs, getattr(props, "uuid", None), bus)
    handle = pynvml.nvmlDeviceGetHandleByIndex(idx)
    energy = lambda: pynvml.nvmlDeviceGetTotalEnergyConsumption(handle)
    # ---- inputs: calibration images only
    raw, _, _, _ = C.role_images(args.base, args.data, (C.CAL_ROLE,))
    prep = C.Prep()
    raw_dev = torch.empty((C.MAX_BATCH, 32, 32, 3), dtype=torch.uint8, device="cuda")
    ids_h = torch.empty(C.MAX_BATCH, dtype=torch.int64, pin_memory=True)
    route_h = torch.empty(C.MAX_BATCH, dtype=torch.int64, pin_memory=True)
    pools = {b: [torch.from_numpy(raw[i * b:(i + 1) * b]).pin_memory() for i in range(max(4, min(16, len(raw) // b)))]
             for b in C.BATCHES}
    rng = np.random.default_rng(0)
    assign = {b: {p: [torch.as_tensor(make_assign(b, sh, K, rng)) for _ in range(8)] for p, sh in PATTERNS.items()}
              for b in C.BATCHES}
    idx_h = torch.empty(4 * C.MAX_BATCH, dtype=torch.int64, pin_memory=True)
    idx_d = torch.empty(4 * C.MAX_BATCH, dtype=torch.int64, device="cuda")

    def pad_to(n):
        return next(p for p in PROBES if p >= n)

    def x_of(host):
        r = raw_dev[:host.shape[0]]
        r.copy_(host, non_blocking=True)
        return prep.p128(r).contiguous()

    def finish(pred, b):
        ids_h[:b].copy_(pred, non_blocking=True)
        stream.synchronize()

    def path(name, b, i):
        x = x_of(pools[b][i % len(pools[b])])
        if name.startswith("fixed-"):
            finish(E["resnet101" if name == "fixed-R101" else "mobilenetv3_large"](x).argmax(1), b); return
        f, g = E["trunk"](x)
        if name == "trunk+branch0":
            finish(E["branch0"](f.contiguous()).argmax(1), b); return
        if name == "masked":
            fc = f.contiguous()
            lg = torch.stack([E[f"branch{k}"](fc) for k in range(K)])
            sel = g.argmax(1)
            finish(lg[sel, torch.arange(b, device="cuda")].argmax(1), b); return
        if name == "per-request":
            route_h[:1].copy_(g.softmax(1).mean(0).argmax()[None], non_blocking=True)
            stream.synchronize()
            finish(E[f"branch{int(route_h[0])}"](f.contiguous()).argmax(1), b); return
        # dispatch-<pattern>: gate is computed and synced (as in deployment), assignment replayed from the pattern
        route_h[:b].copy_(g.argmax(1), non_blocking=True)
        stream.synchronize()
        a = assign[b][name.split("-", 1)[1]][i % 8]
        ans = torch.empty(b, dtype=torch.int64, device="cuda")
        an = a.numpy()
        off = 0
        for k in range(K):
            ix = np.flatnonzero(an == k)
            if len(ix) == 0:
                continue
            up = pad_to(len(ix))
            idx_h[off:off + up].copy_(torch.from_numpy(np.concatenate([ix, np.full(up - len(ix), ix[0])])))
            d = idx_d[off:off + up]
            d.copy_(idx_h[off:off + up], non_blocking=True)
            p = E[f"branch{k}"](f.index_select(0, d).contiguous()).argmax(1)
            ans.index_copy_(0, d[:len(ix)], p[:len(ix)])
            off += up
        finish(ans, b)

    names = ["fixed-R101", "fixed-MNv3-L", "trunk+branch0", "masked", "per-request"] + [f"dispatch-{p}" for p in PATTERNS]

    def measure(name, b):
        with torch.inference_mode(), torch.cuda.stream(stream):
            t_end, i = time.perf_counter() + args.warmup_seconds, 0
            while time.perf_counter() < t_end:
                path(name, b, i); i += 1
            times, e0, start = [], energy(), time.perf_counter()
            while len(times) < args.min_iters or time.perf_counter() - start < args.min_seconds:
                t0 = time.perf_counter(); path(name, b, len(times)); times.append(time.perf_counter() - t0)
            e1 = energy()
        t = np.asarray(times)
        return dict(latency_ms=1000 * float(np.median(t)), latency_p90_ms=1000 * float(np.percentile(t, 90)),
                    ms_per_image=1000 * float(t.sum()) / (b * len(t)), energy_mj_per_image=(e1 - e0) / (b * len(t)))

    with torch.inference_mode(), torch.cuda.stream(stream):            # global warm-up
        t_end = time.perf_counter() + args.global_warmup
        while time.perf_counter() < t_end:
            for nm in names:
                path(nm, 128, 0)
    rows = []
    order_rng = np.random.default_rng(1)
    for rep in range(args.repeats):
        cells = [(nm, b) for nm in names for b in C.BATCHES]
        order_rng.shuffle(cells)
        for nm, b in cells:
            r = dict(repeat=rep, path=nm, batch=b, **measure(nm, b))
            rows.append(r); C.log(event="cell", **r)
    agg = {}
    for nm in names:
        for b in C.BATCHES:
            rs = [r for r in rows if r["path"] == nm and r["batch"] == b]
            agg[f"{nm}/{b}"] = {k: float(np.median([r[k] for r in rs])) for k in ("latency_ms", "latency_p90_ms",
                                                                               "ms_per_image", "energy_mj_per_image")}
    C.write(out / "path.json", dict(gpu=gpu, K=K, split=split, system=str(args.system) if args.system else None,
                                    patterns=PATTERNS, rows=rows, median=agg, receipts=receipts,
                                    note="Calibration images only. Timing is weight-independent; accuracy not measured here."))
    L = ["# Trunk/branch execution path on the A40 (calibration images, TensorRT FP16, pipeline level)", "",
         "Saving vs fixed ResNet101 in ms/image (latency) / mJ per image (energy). Median of repeats.", "",
         "| path | " + " | ".join(f"B{b}" for b in C.BATCHES) + " |", "|---|" + "---|" * len(C.BATCHES)]
    for nm in names:
        cells = []
        for b in C.BATCHES:
            r, ref = agg[f"{nm}/{b}"], agg[f"fixed-R101/{b}"]
            cells.append(f"{100 * (1 - r['ms_per_image'] / ref['ms_per_image']):+.0f}% / "
                         f"{100 * (1 - r['energy_mj_per_image'] / ref['energy_mj_per_image']):+.0f}%")
        L.append(f"| {nm} | " + " | ".join(cells) + " |")
    C.write_md(out / "path.md", L)


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--base", type=Path, required=True)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--stage-a", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--system", type=Path, default=None, help="trained system dir (best.pt); default K=4 MNv3-L copies")
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--min-seconds", type=float, default=3.0)
    p.add_argument("--min-iters", type=int, default=50)
    p.add_argument("--warmup-seconds", type=float, default=1.0)
    p.add_argument("--global-warmup", type=float, default=20.0)
    p.add_argument("--allow-other-gpu", action="store_true")
    run(p.parse_args(argv))


if __name__ == "__main__":
    main()
