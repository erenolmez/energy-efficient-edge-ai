"""Strengths router on the A40 (same experiment as pc_tests/strengths_router.py on the PC, with A40 TensorRT costs).

Bank: the eight Stage A TensorRT FP16 engines (as jobs 4/5). Router backbone: the job 5 ResNet8x2 checkpoint
(class-pretrained on classifier_train 40k), unchanged. New heads (development 8k = classifier_validation + router_train,
15% of it held out for early stopping), inputs = ResNet8x2 pooled features + its max softmax:
  pairwise   28 pairs x 3-way softmax ("A right, B wrong" / "B right, A wrong" / tie)
             pv: score_j = P(j right, R101 wrong) - P(R101 right, j wrong);  pb: Borda mean over the other 7 models
  cheapest   8-way softmax: cheapest model (this B's and objective's A40 cost order) that is right; R101 when none is
             score_j = P(cheapest-correct is j or cheaper); score_R101 = 1 (R101 is the most expensive model)
Each router (backbone + head + score layer) is exported as a TensorRT FP16 engine (parity-checked) like the job 5 router.
Policies (router_suite families): one model per request (head-batch) and per-image sub-batches (head-8way, all 8 models
or MNv3-L / R101 only). Lock on router_calibration 2k: cheapest within 1 pp of ResNet101 per family, B and objective,
fixed classifiers compete; a fallback family is still timed as "forced" (reported as fallback, not as a routing win).

Phases (one Slurm job each):
  calibrate   development/calibration passes, complementarity (dev, cal), A40 cost table, heads, router engines, lock
  heldout     official CIFAR-100 test 10k (a follow-up comparison: seen before): complementarity (test), offline
              accuracy of every locked arm, timed serving (latency, NVML energy), report
Only accuracy, latency and energy are reported.
"""
from __future__ import annotations

import argparse
import inspect
import json
import os
from pathlib import Path
import sys

import numpy as np

from hpc.a40_serving import make_stream, require, sha256, summarize_times, write, log
from hpc.a40_cascades import (accuracy_and_random, pad_size, boot_ci, lock_choice, BATCHES, OBJECTIVES, REFERENCE, FIRST,
                              MAX_BATCH, SIZE, STATIC, BUDGET_PP, DEV_ROLES, CAL_ROLE)
from hpc.router_suite import BATCH_LEVEL, simulate2, request_cost2, Executor, measure_serial
from hpc.a40_routers2 import router_net, head_net
from hpc import strengths_complementarity as CP

SEED = 42
PAIRS = [(a, b) for a in range(8) for b in range(a + 1, 8)]
_r = lambda hi, step: [round(float(x), 4) for x in np.arange(0, hi + 1e-9, step)]
GRID = {"pv-batch": _r(0.05, 0.0025), "pb-batch": _r(0.10, 0.005), "cc-batch": _r(0.40, 0.01),
        "pv-sub8": _r(0.30, 0.01), "pv-sub2": _r(0.30, 0.01), "cc-sub8": _r(0.50, 0.02)}
FAMILIES = tuple(GRID)
FAMILY_LABEL = {"pv-batch": "pairwise vs R101, one model/batch", "pb-batch": "pairwise Borda ranking, one model/batch",
                "cc-batch": "cheapest-correct 8-way, one model/batch", "pv-sub8": "pairwise vs R101, sub-batches (8 models)",
                "pv-sub2": "pairwise vs R101, sub-batches (MNv3-L / R101)", "cc-sub8": "cheapest-correct, sub-batches (8 models)"}
SH = CP.SHORT


# ------------------------------------------------------------------ heads (identical recipe to the PC run)

def cost_order(table, b, o):
    k = 0 if o == "latency" else 1
    return [int(j) for j in np.argsort([table["first"][f"fixed{j}"][str(b)][k] for j in range(8)], kind="stable")]


def cheapest_label(correct8, order, ref):
    lab = np.full(correct8.shape[1], ref)
    for j in reversed(order):
        lab[correct8[j]] = j
    return lab


def pair_targets(correct8):
    t = np.zeros((correct8.shape[1], len(PAIRS)), np.int64)
    for p, (a, b) in enumerate(PAIRS):
        t[correct8[a] & ~correct8[b], p] = 0
        t[~correct8[a] & correct8[b], p] = 1
        t[correct8[a] == correct8[b], p] = 2
    return t


def train_ce_head(feats, conf, target, groups, dev_mask, hidden, seed=SEED, epochs=400):
    import torch
    import torch.nn.functional as F
    torch.manual_seed(seed)
    z = torch.as_tensor(np.concatenate([feats, conf[:, None]], 1)[dev_mask], dtype=torch.float32, device="cuda")
    y = torch.as_tensor(target[dev_mask], dtype=torch.int64, device="cuda")
    if y.ndim == 1:
        y = y[:, None]
    k = groups
    perm = np.random.default_rng(seed).permutation(len(z))
    nv = int(0.15 * len(z))
    va, tr = torch.as_tensor(perm[:nv], device="cuda"), torch.as_tensor(perm[nv:], device="cuda")
    head = head_net(feats.shape[1], hidden=hidden, outputs=y.shape[1] * k).cuda()
    head.mu.copy_(z[tr].mean(0)); head.sd.copy_(z[tr].std(0).clamp_min(1e-6))
    opt = torch.optim.Adam(head.parameters(), lr=1e-3, weight_decay=1e-4)
    ce = lambda ix: F.cross_entropy(head(z[ix]).view(len(ix), y.shape[1], k).reshape(-1, k), y[ix].reshape(-1))
    best = (float("inf"), 0, None)
    for ep in range(epochs):
        head.train()
        for idx in tr[torch.randperm(len(tr), device="cuda")].split(512):
            loss = ce(idx)
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
        head.eval()
        with torch.no_grad():
            v = float(ce(va))
        if v < best[0]:
            best = (v, ep + 1, {n_: t.detach().clone() for n_, t in head.state_dict().items()})
        elif ep + 1 - best[1] >= 30:
            break
    head.load_state_dict(best[2])
    return head.eval(), dict(val_ce=best[0], best_epoch=best[1], train_images=int(len(tr)), holdout_images=nv)


def score_matrix(mode, ref, order=None):
    """Linear map from head probabilities to the 8 bank scores (ONNX/TensorRT friendly)."""
    if mode in ("pv", "pb"):
        M = np.zeros((len(PAIRS), 8), np.float32)
        for p, (a, b) in enumerate(PAIRS):
            if mode == "pb":
                M[p, a], M[p, b] = 1 / 7, -1 / 7
            elif b == ref:
                M[p, a] = 1.0
            elif a == ref:
                M[p, b] = -1.0
        return M
    pos = {j: i for i, j in enumerate(order)}
    require(order[-1] == ref, "cheapest-correct scores assume ResNet101 is the most expensive model")
    return np.array([[1.0 if pos[k] <= pos[j] else 0.0 for j in range(8)] for k in range(8)], np.float32)


def strength_net(net, head, mode, ref, order=None):
    """(n, 109): 100 class logits + 8 bank scores + own-answer column (-10, never chosen)."""
    import torch
    from torch import nn

    class Fused(nn.Module):
        def __init__(self):
            super().__init__()
            self.net, self.head = net, head
            self.register_buffer("M", torch.tensor(score_matrix(mode, ref, order)))

        def forward(self, x):
            h = self.net.features(x)
            lg = self.net.fc(h)
            c = lg.softmax(1).max(1, keepdim=True).values
            o = self.head(torch.cat([h, c], 1))
            n = o.shape[0]
            if mode in ("pv", "pb"):
                q = o.view(n, len(PAIRS), 3).softmax(2)
                pr = q[:, :, 0] - q[:, :, 1]
            else:
                pr = o.softmax(1)
            s = pr @ self.M
            own = s[:, :1] * 0 - 10.0
            return torch.cat([lg, s, own], 1)

    return Fused()


# ------------------------------------------------------------------ run

def run(args):
    import torch
    import torch.nn.functional as F
    from torchvision.datasets import CIFAR100
    import tensorrt as trt
    import pynvml
    from hpc.a40_engines import match_device
    from hpc.clean_protocol import validate_split
    from hpc.scratch_recipes import make_plan

    heldout = args.phase == "heldout"
    require(os.environ.get("SLURM_JOB_ID"), "Run on a Slurm allocation, not a login node")
    require(torch.cuda.is_available(), "Needs the A40")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    gpu = torch.cuda.get_device_name(0)
    require("A40" in gpu or args.allow_other_gpu, f"Expected an A40, got {gpu}")
    cal_dir, out = args.output / "calibration", args.output / ("heldout" if heldout else "calibration")
    require(not out.exists(), f"{out} exists; each phase runs once")
    code_sha = {p.name: sha256(p) for p in (Path(__file__), Path(__file__).with_name("router_suite.py"),
                                            Path(__file__).with_name("strengths_complementarity.py"))}
    engines_json = json.loads((args.stage_a / "engines.json").read_text())
    names = [m["model"] for m in engines_json["engines"]]
    require(names == CP.NAMES, f"Stage A engine order differs: {names}")
    require(engines_json["device"]["name"] == gpu, "GPU model differs from stage A")
    ref, mnl = names.index(REFERENCE), names.index(FIRST)
    lock = None
    if heldout:
        lock = json.loads((cal_dir / "lock.json").read_text())
        require(lock.get("phase") == "calibration" and lock.get("test_evaluated") is False, "Not a calibration lock")
        for path, digest in lock["files"].items():
            require(sha256(path) == digest, f"Locked file changed: {path}")
        require(lock["code_sha256"] == code_sha, "Strengths code changed since the lock")
    out.mkdir(parents=True)
    (out / "engines").mkdir(exist_ok=True)

    split = json.loads((args.base / "split_seed42.json").read_text())
    plan = make_plan()
    if heldout:
        ds = CIFAR100(args.data, train=False, download=False)
        require(len(ds) == 10000, "Expected the official 10k CIFAR-100 test set")
        images, labels = np.ascontiguousarray(ds.data), np.asarray(ds.targets, int)
        role = np.full(len(labels), 2)
    else:
        ds = CIFAR100(args.data, train=True, download=False)  # never the test set here
        validate_split(split, ds.targets)
        parts = [np.asarray(split["indices"][r]) for r in DEV_ROLES + (CAL_ROLE,)]
        idx = np.concatenate(parts)
        role = np.concatenate([np.full(len(p), 0 if i < len(DEV_ROLES) else 1) for i, p in enumerate(parts)])
        images, labels = np.ascontiguousarray(ds.data[idx]), np.asarray(ds.targets, int)[idx]
    n = len(labels)
    log(event="data", phase=args.phase, images=n, test=heldout)

    pynvml.nvmlInit()
    props = torch.cuda.get_device_properties(0)
    devices = [(i, pynvml.nvmlDeviceGetUUID(h), pynvml.nvmlDeviceGetPciInfo(h).busId)
               for i in range(pynvml.nvmlDeviceGetCount()) for h in [pynvml.nvmlDeviceGetHandleByIndex(i)]]
    nvml_index, _ = match_device(devices, getattr(props, "uuid", None))
    handle = pynvml.nvmlDeviceGetHandleByIndex(nvml_index)
    energy = lambda: pynvml.nvmlDeviceGetTotalEnergyConsumption(handle)

    logger = trt.Logger(trt.Logger.WARNING)
    stream = torch.cuda.Stream()
    ALLOC = getattr(trt, "ExecutionContextAllocationStrategy", None)
    if ALLOC is not None and not hasattr(ALLOC, "ON_PROFILE_CHANGE"):
        ALLOC = None
    RPROFS = [(b, b, b) for b in STATIC] + [(1, 32, MAX_BATCH)]

    class Engine:                                   # as hpc/a40_routers2.py
        def __init__(self, blob, profiles, out_cols=100):
            self.runtime = trt.Runtime(logger)
            self.engine = self.runtime.deserialize_cuda_engine(blob)
            require(self.engine is not None, "Engine deserialization failed")
            io = [self.engine.get_tensor_name(i) for i in range(self.engine.num_io_tensors)]
            self.inp = next(x for x in io if self.engine.get_tensor_mode(x) == trt.TensorIOMode.INPUT)
            self.outp = next(x for x in io if self.engine.get_tensor_mode(x) == trt.TensorIOMode.OUTPUT)
            self.output = torch.empty((MAX_BATCH, out_cols), device="cuda", dtype=torch.float32)
            self.ctx, self.shape = {}, {}
            for k, (lo, _, hi) in enumerate(profiles):
                c = (self.engine.create_execution_context(ALLOC.ON_PROFILE_CHANGE) if ALLOC
                     else self.engine.create_execution_context())
                require(c is not None, "Execution context allocation failed")
                require(c.set_optimization_profile_async(k, stream.cuda_stream), "Profile select failed")
                c.set_tensor_address(self.outp, self.output.data_ptr())
                self.ctx[lo if lo == hi else "dynamic"] = c
                self.shape[id(c)] = None
            stream.synchronize()

        def __call__(self, x):
            b = x.shape[0]
            c = self.ctx[b] if b in self.ctx else self.ctx["dynamic"]
            if self.shape[id(c)] != b:
                require(c.set_input_shape(self.inp, tuple(x.shape)), "Input shape rejected")
                self.shape[id(c)] = b
            c.set_tensor_address(self.inp, x.data_ptr())
            require(c.execute_async_v3(torch.cuda.current_stream().cuda_stream), "TensorRT execution failed")
            return self.output[:b]

    def build_engine(module, key):
        onnx_p, eng_p = out / "engines" / f"{key}.onnx", out / "engines" / f"{key}_fp16.engine"
        kw = dict(input_names=["input"], output_names=["out"], opset_version=17,
                  dynamic_axes={"input": {0: "batch"}, "out": {0: "batch"}})
        if "dynamo" in inspect.signature(torch.onnx.export).parameters:
            kw["dynamo"] = False
        with torch.no_grad():
            torch.onnx.export(module, torch.zeros(2, 3, 32, 32, device="cuda"), str(onnx_p), **kw)
        builder = trt.Builder(logger)
        network = builder.create_network(0)
        parser = trt.OnnxParser(network, logger)
        require(parser.parse(onnx_p.read_bytes()), f"{key} ONNX parse failed")
        config = builder.create_builder_config()
        config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 256 * 1024 ** 2)
        config.set_flag(trt.BuilderFlag.FP16)
        for lo, opt, hi in RPROFS:
            prof = builder.create_optimization_profile()
            prof.set_shape("input", (lo, 3, 32, 32), (opt, 3, 32, 32), (hi, 3, 32, 32))
            config.add_optimization_profile(prof)
        blob = builder.build_serialized_network(network, config)
        require(blob is not None, f"{key} engine build failed")
        eng_p.write_bytes(bytes(blob))
        return eng_p

    files = {}
    E = []
    for nm in names:
        m = next(e for e in engines_json["engines"] if e["model"] == nm)
        p = Path(m["engine"])
        require(sha256(p) == m["engine_sha256"], f"Stage A engine changed: {p}")
        files[str(p)] = m["engine_sha256"]
        E.append(Engine(p.read_bytes(), [tuple(x) for x in m["profiles"]]))
    mu = torch.tensor(plan["normalization_mean"], device="cuda").view(1, 3, 1, 1)
    sd = torch.tensor(plan["normalization_std"], device="cuda").view(1, 3, 1, 1)
    raw_dev = torch.empty((MAX_BATCH, 32, 32, 3), dtype=torch.uint8, device="cuda")
    x128_dev = torch.empty((MAX_BATCH, 3, SIZE, SIZE), dtype=torch.float32, device="cuda")
    x32_dev = torch.empty((MAX_BATCH, 3, 32, 32), dtype=torch.float32, device="cuda")

    def prep128(raw):
        b = raw.shape[0]
        y = F.interpolate(raw.permute(0, 3, 1, 2).float(), size=(SIZE, SIZE), mode="bilinear", align_corners=False)
        y = y.round_().clamp_(0, 255).div_(255)
        x = x128_dev[:b]
        torch.sub(y, mu, out=x)
        return x.div_(sd)

    def prep32(raw):
        b = raw.shape[0]
        x = x32_dev[:b]
        torch.sub(raw.permute(0, 3, 1, 2).float().div_(255), mu, out=x)
        return x.div_(sd)

    # ---- pass 1: bank engines (pred, conf) + router features (PyTorch FP32, as job 5)
    r_ck = args.router
    require(r_ck.exists(), f"Router checkpoint missing: {r_ck}")
    files[str(r_ck)] = sha256(r_ck)
    net = router_net().cuda().eval()
    net.load_state_dict(torch.load(r_ck, map_location="cpu", weights_only=False)["state"], strict=True)
    host_all = torch.from_numpy(images).pin_memory()
    preds8, confs8 = np.zeros((8, n), np.int64), np.zeros((8, n), np.float32)
    feats, rconf = np.zeros((n, net.dim), np.float32), np.zeros(n, np.float32)
    with torch.inference_mode(), torch.cuda.stream(stream):
        for a in range(0, n, MAX_BATCH):
            h = host_all[a:a + MAX_BATCH]
            raw = raw_dev[:len(h)]
            raw.copy_(h, non_blocking=True)
            x = prep128(raw)
            for j in range(8):
                c_, p_ = E[j](x).float().softmax(1).max(1)
                preds8[j, a:a + len(h)] = p_.cpu().numpy(); confs8[j, a:a + len(h)] = c_.cpu().numpy()
            f_ = net.features(prep32(raw))
            feats[a:a + len(h)] = f_.cpu().numpy(); rconf[a:a + len(h)] = net.fc(f_).softmax(1).max(1).values.cpu().numpy()
        stream.synchronize()
    correct8 = preds8 == labels[None]
    np.savez(out / "pass.npz", preds=preds8, confs=confs8, labels=labels, role=role)
    log(event="pass", fixed_accuracy={nm: 100 * float(c.mean()) for nm, c in zip(names, correct8)})

    # ---- complementarity (descriptive; fits nothing)
    if heldout:
        d = np.load(cal_dir / "pass.npz")
        dm = d["role"] == 0
        allp = np.concatenate([d["preds"][:, dm], preds8], 1); allc = np.concatenate([d["confs"][:, dm], confs8], 1)
        alll = np.concatenate([d["labels"][dm], labels]); fit = np.arange(len(alll)) < dm.sum()
        comp = dict(test=CP.analyse(allp, allc, alll, fit_mask=fit, eval_mask=~fit),
                    stability_dev_vs_test=CP.class_stability(allp, alll, fit, ~fit))
        md = [CP.markdown(comp["test"], "Test 10k (follow-up; seen before), A40 TensorRT bank"),
              CP.stability_markdown(comp["stability_dev_vs_test"], "Per-class strengths: development 8k (A) vs test 10k (B)")]
    else:
        comp = dict(development=CP.analyse(preds8, confs8, labels, eval_mask=role == 0),
                    calibration=CP.analyse(preds8, confs8, labels, fit_mask=role == 0, eval_mask=role == 1),
                    stability_dev_vs_cal=CP.class_stability(preds8, labels, role == 0, role == 1))
        md = [CP.markdown(comp["development"], "Development 8k, A40 TensorRT bank"),
              CP.markdown(comp["calibration"], "Calibration 2k, A40 TensorRT bank"),
              CP.stability_markdown(comp["stability_dev_vs_cal"], "Per-class strengths: development (A) vs calibration (B)")]
    write(out / "complementarity.json", comp)
    (out / "complementarity.md").write_text("\n\n".join(md) + "\n", encoding="utf-8")

    backend = type("B", (), {})()
    backend.stream, backend.prep128, backend.prep32 = stream, prep128, prep32
    backend.bank = lambda j, x: E[j](x)
    RT = {}
    backend.router = lambda key, x32: RT[key](x32)
    ex0 = Executor(backend, ref, mnl, MAX_BATCH)

    def window(step, seconds, warm):
        with torch.inference_mode(), torch.cuda.stream(stream):
            t, e, _ = measure_serial(lambda i: (step(), None)[1], 1, 1, energy, seconds, warm)
        return [1000 * float(np.median(t)), e / len(t)]

    # ---- A40 cost table for the bank (calibration) or the locked one
    if heldout:
        table = lock["cost_table"]
    else:
        rng = np.random.default_rng(args.seed)
        table = dict(first={}, sub={}, sub_pad={}, note="A40 TensorRT FP16; per request / per call: [median ms, mean mJ]")
        with torch.inference_mode(), torch.cuda.stream(stream):
            raw_dev.copy_(host_all[:MAX_BATCH]); prep128(raw_dev)
        stream.synchronize()
        for j in range(8):
            table["sub"][str(j)], table["sub_pad"][str(j)] = [None], [None]
            for k in range(1, MAX_BATCH + 1):
                ix = np.sort(rng.choice(MAX_BATCH, k, replace=False))
                up = next(s for s in STATIC if s >= k)
                dyn = window(lambda: (ex0._sub(j, ix, x128_dev, 0), stream.synchronize()), args.cost_seconds, 0.03)
                if up == k:
                    padc = dyn
                else:
                    ex0.pad_to = {j: [0] + [next(s for s in STATIC if s >= q) for q in range(1, MAX_BATCH + 1)]}
                    padc = window(lambda: (ex0._sub(j, ix, x128_dev, 0), stream.synchronize()), args.cost_seconds, 0.03)
                    ex0.pad_to = None
                table["sub"][str(j)].append(dyn); table["sub_pad"][str(j)].append(padc)
            log(event="cost_sub", model=names[j], ms_1=table["sub"][str(j)][1][0], ms_128=table["sub"][str(j)][128][0])
        table["sync"] = window(lambda: stream.synchronize(), 0.5, 0.05)
        for b in BATCHES:
            for j in range(8):
                pol = dict(family="fixed", model=j)

                def stepf(pol=pol, b=b):
                    raw = raw_dev[:b]; raw.copy_(host_all[:b], non_blocking=True)
                    ex0.serve(pol, raw, b)
                table["first"].setdefault(f"fixed{j}", {})[str(b)] = window(stepf, 1.0, 0.2)
            log(event="cost_fixed", batch=b, **{names[j]: table["first"][f"fixed{j}"][str(b)][0] for j in range(8)})

    # ---- heads (calibration) and router engines
    if heldout:
        heads = lock["heads"]
    else:
        heads = dict(fit="development 8k (classifier_validation + router_train), 15% held out for early stopping", cheapest={})
        dev = role == 0
        ph, fit = train_ce_head(feats, rconf.astype(float), pair_targets(correct8), 3, dev, hidden=128)
        hp = out / "pairwise_head.pt"
        torch.save(dict(state={k: v.cpu() for k, v in ph.state_dict().items()}, meta=fit), hp)
        heads["pairwise"] = dict(path=str(hp), fit=fit)
        log(event="head", head="pairwise", **fit)
        orders = {}
        for b in BATCHES:
            for o in OBJECTIVES:
                orders.setdefault(tuple(cost_order(table, b, o)), []).append(f"{b}|{o}")
        for i, (order, uses) in enumerate(orders.items()):
            key = f"cc{i}"
            lab = cheapest_label(correct8, list(order), ref)
            hh, fit = train_ce_head(feats, rconf.astype(float), lab, 8, dev, hidden=64)
            hp = out / f"{key}_head.pt"
            torch.save(dict(state={k: v.cpu() for k, v in hh.state_dict().items()}, meta=fit), hp)
            heads["cheapest"][key] = dict(path=str(hp), order=list(order), order_names=[SH[j] for j in order], used_for=uses, fit=fit)
            log(event="head", head=key, order=[SH[j] for j in order], **fit)
    mods = {}
    ph = head_net(net.dim, hidden=128, outputs=len(PAIRS) * 3)
    ph.load_state_dict(torch.load(heads["pairwise"]["path"], map_location="cpu", weights_only=False)["state"])
    ph = ph.cuda().eval()
    for m in ("pv", "pb"):
        mods[m] = strength_net(net, ph, m, ref).cuda().eval()
    for key, dct in heads["cheapest"].items():
        hh = head_net(net.dim, hidden=64, outputs=8)
        hh.load_state_dict(torch.load(dct["path"], map_location="cpu", weights_only=False)["state"])
        mods[key] = strength_net(net, hh.cuda().eval(), "cc", ref, dct["order"]).cuda().eval()
    eng_paths = lock["router_engines"] if heldout else {k: str(build_engine(mm, k)) for k, mm in mods.items()}
    parity = {}
    with torch.inference_mode(), torch.cuda.stream(stream):
        raw = raw_dev[:MAX_BATCH]; raw.copy_(host_all[:MAX_BATCH], non_blocking=True)
        x32 = prep32(raw)
        for k, p in eng_paths.items():
            RT[k] = Engine(Path(p).read_bytes(), RPROFS, out_cols=109)
            o_e, o_t = RT[k](x32).float(), mods[k](x32).float()
            parity[k] = dict(argmax_agreement=float((o_e[:, :100].argmax(1) == o_t[:, :100].argmax(1)).float().mean()),
                             max_score_abs_diff=float((o_e[:, 100:108] - o_t[:, 100:108]).abs().max()))
            require(parity[k]["argmax_agreement"] >= 0.99 and parity[k]["max_score_abs_diff"] < 0.05, f"{k} parity failed: {parity[k]}")
    stream.synchronize()
    log(event="router_parity", **{k: round(v["max_score_abs_diff"], 4) for k, v in parity.items()})
    if not heldout:
        for k, p in eng_paths.items():
            files[p] = sha256(p)
        files[heads["pairwise"]["path"]] = sha256(heads["pairwise"]["path"])
        for dct in heads["cheapest"].values():
            files[dct["path"]] = sha256(dct["path"])

    # ---- pass 2: router engine scores (used everywhere)
    S = {k: np.zeros((n, 9)) for k in RT}
    with torch.inference_mode(), torch.cuda.stream(stream):
        for a in range(0, n, MAX_BATCH):
            h = host_all[a:a + MAX_BATCH]
            raw = raw_dev[:len(h)]
            raw.copy_(h, non_blocking=True)
            x32 = prep32(raw)
            for k, eng in RT.items():
                S[k][a:a + len(h)] = eng(x32).float()[:, 100:109].cpu().numpy()
        stream.synchronize()
    preds = {j: preds8[j] for j in range(8)}
    confs = {j: confs8[j].astype(float) for j in range(8)}
    for k in RT:
        preds[k], confs[k] = np.zeros(n, int), np.ones(n)
    correct = np.concatenate([correct8, np.zeros((1, n), bool)], 0)

    # ---- router first-stage costs (calibration)
    if not heldout:
        for b in BATCHES:
            for k in RT:
                def stepr(k=k, b=b):
                    raw = raw_dev[:b]; raw.copy_(host_all[:b], non_blocking=True)
                    ex0._first(k, raw, None, b)
                table["first"].setdefault(k, {})[str(b)] = window(stepr, 1.0, 0.2)
            log(event="cost_router", batch=b, **{k: table["first"][k][str(b)][0] for k in RT})
    pad_to = {j: [0] + [pad_size(k, table["sub"][str(j)][k][0], table["sub_pad"][str(j)][k][0]) for k in range(1, MAX_BATCH + 1)]
              for j in range(8)}
    tab = dict(table)
    tab["sub"] = {str(j): [None] + [table["sub_pad"][str(j)][k] if pad_to[j][k] != k else table["sub"][str(j)][k]
                                    for k in range(1, MAX_BATCH + 1)] for j in range(8)}
    fixed_cost = lambda j, b, o: table["first"][f"fixed{j}"][str(b)][0 if o == "latency" else 1]

    def cost_of(pol, calls, b, o):
        if pol["family"] == "fixed":
            return fixed_cost(int(pol["model"]), b, o) / b
        return sum(request_cost2(c, b, tab, o) for c in calls) / len(calls) / b

    def policies(fam, b, o):
        order = cost_order(table, b, o)
        cc = next(k for k, dct in heads["cheapest"].items() if f"{b}|{o}" in dct["used_for"])
        res = []
        for mg in GRID[fam]:
            if fam.endswith("batch"):
                pol = dict(family="head-batch", router={"pv-batch": "pv", "pb-batch": "pb", "cc-batch": cc}[fam],
                           margin=mg, order=order, name=f"margin={mg}")
            else:
                pol = dict(family="head-8way", router=cc if fam == "cc-sub8" else "pv", margin=mg,
                           order=[mnl, ref] if fam == "pv-sub2" else order, name=f"margin={mg}")
            pol["suite_family"] = fam
            res.append(pol)
        return res

    # ---- lock (calibration)
    if not heldout:
        ci = np.flatnonzero(role == 1)
        grid_rows, locked = [], {}
        for b in BATCHES:
            crng = np.random.default_rng([args.seed + 11, b])
            draws = [ci[make_stream(len(ci), b, crng)[0]] for _ in range(1 if b == 1 else args.draws)]
            for o in OBJECTIVES:
                cands = {}
                for fam in FAMILIES + ("fixed",):
                    cands[fam] = []
                    pols = ([dict(family="fixed", model=j, name=f"fixed {names[j]}") for j in range(8)] if fam == "fixed"
                            else policies(fam, b, o))
                    for pol in pols:
                        accs, cost, shares = [], [], np.zeros(9)
                        for bt in draws:
                            calls, lab = simulate2(pol, bt, preds, confs, S, ref, mnl)
                            got, _ = accuracy_and_random(correct, bt, lab, b == 1 or pol["family"] in BATCH_LEVEL)
                            accs.append(100 * got.mean()); cost.append(cost_of(pol, calls, b, o))
                            shares += np.bincount(lab.ravel(), minlength=9) / lab.size
                        row = dict(batch=b, objective=o, family=fam, policy=pol, acc=float(np.mean(accs)),
                                   cost={o: float(np.mean(cost))}, shares=(shares / len(draws)).tolist())
                        row["saving_pct"] = 100 * (1 - row["cost"][o] * b / fixed_cost(ref, b, o))
                        cands[fam].append(row); grid_rows.append(row)
                ref_row = next(r for r in cands["fixed"] if r["policy"]["model"] == ref)
                for fam in cands:
                    for row in cands[fam]:
                        row["gap_pp"] = row["acc"] - ref_row["acc"]
                for fam in FAMILIES:
                    best = lock_choice(cands[fam] + cands["fixed"], ref_row["acc"], o, BUDGET_PP) or ref_row
                    Lk = dict(family=fam, batch=b, objective=o, fallback=best["family"] == "fixed", policy=best["policy"],
                              cal_acc=best["acc"], cal_gap_pp=best["gap_pp"], predicted_saving_pct=best["saving_pct"],
                              shares=best["shares"], forced=None)
                    if Lk["fallback"]:
                        rows = cands[fam]
                        ok = [r for r in rows if r["gap_pp"] >= -BUDGET_PP - 1e-9]
                        fb = min(ok, key=lambda r: (r["cost"][o], -r["acc"])) if ok else max(rows, key=lambda r: r["acc"])
                        Lk["forced"] = dict(policy=fb["policy"], cal_acc=fb["acc"], cal_gap_pp=fb["gap_pp"],
                                            predicted_saving_pct=fb["saving_pct"], within_budget=bool(ok), shares=fb["shares"])
                    locked[f"{fam}|{b}|{o}"] = Lk
                    log(event="lock", key=f"{fam}|{b}|{o}", fallback=Lk["fallback"], name=best["policy"]["name"],
                        gap=round(best["gap_pp"], 2), saving=round(best["saving_pct"], 1))
        write(out / "grid.json", grid_rows)
        write(out / "lock.json", dict(phase="calibration", test_evaluated=False, gpu=gpu, job=os.environ.get("SLURM_JOB_ID"),
                                      code_sha256=code_sha, files=files, cost_table=table, heads=heads, router_engines=eng_paths,
                                      parity=parity, locked=locked,
                                      calibration_accuracy={SH[j]: 100 * float(correct8[j, role == 1].mean()) for j in range(8)}))
        (out / "locks.md").write_text(lock_markdown(locked, names) + "\n", encoding="utf-8")
        log(event="calibration_done", fallbacks=sum(v["fallback"] for v in locked.values()), locks=len(locked))
        return

    # ---- held-out: offline accuracy of every arm on the whole test stream, then timed serving
    ex = Executor(backend, ref, mnl, MAX_BATCH, pad_to=pad_to if args.pad else None)
    locked = lock["locked"]
    srng, brng = np.random.default_rng(args.seed + 1), np.random.default_rng(args.seed + 3)
    offline, timing = [], []
    allp = np.concatenate([preds8, np.full((1, n), -1)], 0)
    for b in BATCHES:
        bt = make_stream(n, b, srng, None)[0]
        nb = len(bt)
        refc = correct[ref][bt].astype(float)
        arms = {f"fixed {SH[j]}": dict(family="fixed", model=j, name=f"fixed {names[j]}") for j in (ref, mnl)}
        keys = {}
        for key, Lk in locked.items():
            if Lk["batch"] != b:
                continue
            fam, o = Lk["family"], Lk["objective"]
            if Lk["fallback"]:
                nm = f"fixed {SH[int(Lk['policy']['model'])]}"
                arms.setdefault(nm, Lk["policy"]); keys.setdefault(nm, []).append(f"{o[0]} ({fam} fallback)")
                nm = f"{fam} (forced): {Lk['forced']['policy']['name']}"
                arms.setdefault(nm, Lk["forced"]["policy"]); keys.setdefault(nm, []).append(f"{o[0]} forced")
            else:
                nm = f"{fam}: {Lk['policy']['name']}"
                arms.setdefault(nm, Lk["policy"]); keys.setdefault(nm, []).append(o[0])
        labs = {}
        for nm, pol in arms.items():
            calls, lab = simulate2(pol, bt, preds, confs, S, ref, mnl)
            got, _ = accuracy_and_random(correct, bt, lab, b == 1 or pol["family"] in BATCH_LEVEL)
            labs[nm] = lab
            offline.append(dict(batch=b, arm=nm, locks=keys.get(nm, []), policy=pol, accuracy=100 * float(got.mean()),
                                gap_pp=100 * float(got.mean() - refc.mean()),
                                gap_ci=[100 * v for v in boot_ci(got.astype(float) - refc, brng, args.boot)],
                                shares=(np.bincount(lab.ravel(), minlength=9) / lab.size).tolist(),
                                predicted_saving_pct={o: 100 * (1 - cost_of(pol, calls, b, o) * b / fixed_cost(ref, b, o))
                                                      for o in OBJECTIVES}))
            log(event="offline", batch=b, arm=nm, acc=round(offline[-1]["accuracy"], 2), gap=round(offline[-1]["gap_pp"], 2))
        host = torch.from_numpy(np.ascontiguousarray(images[bt.reshape(-1)])).pin_memory()

        def load(i):
            raw = raw_dev[:b]; raw.copy_(host[i * b:(i + 1) * b], non_blocking=True); return raw

        plan_arms = list(arms.items()) + [("router only (pairwise)", "pv")]
        for rep in range(args.repeats):
            order = list(range(len(plan_arms)))
            np.random.default_rng([args.seed, b, rep]).shuffle(order)
            for o_ in order:
                nm, pl = plan_arms[o_]
                if isinstance(pl, str):
                    step = (lambda i, key=pl: (ex._first(key, load(i), None, b), None)[1])
                else:
                    step = (lambda i, pol=pl: ex.serve(pol, load(i), b))
                with torch.inference_mode(), torch.cuda.stream(stream):
                    times, e, served = measure_serial(step, nb, b, energy, args.min_seconds, args.warmup_seconds)
                row = summarize_times(times, e, b * len(times))
                row.update(batch=b, arm=nm, repeat=rep)
                if not isinstance(pl, str):
                    row["served_accuracy"] = 100 * float((served == labels[bt]).mean())
                    row["served_vs_offline_mismatch"] = int((served != allp[labs[nm], bt]).sum())
                timing.append(row); log(event="timing", **row)
        write(out / "partial.json", dict(timing=timing, offline=offline))
    free, total = torch.cuda.mem_get_info()
    res = dict(label="HELD-OUT strengths router (follow-up comparison: the test set has been seen before), A40 TensorRT FP16, "
                     "locks from router_calibration 2k", gpu=gpu, job=os.environ.get("SLURM_JOB_ID"), code_sha256=code_sha,
               fixed_accuracy={SH[j]: 100 * float(correct8[j].mean()) for j in range(8)}, offline=offline, timing=timing,
               vram=dict(free_gib=free / 2 ** 30, total_gib=total / 2 ** 30, resident_models=8, loads_evictions=0),
               repeats=args.repeats)
    write(out / "strengths_heldout.json", res)
    (out / "strengths_heldout.md").write_text(heldout_markdown(res, lock, names) + "\n", encoding="utf-8")
    log(event="heldout_done")


def lock_markdown(locked, names):
    L = ["| B | family | objective | locked | cal gap | predicted A40 saving |", "|---|---|---|---|---|---|"]
    for v in locked.values():
        if v["fallback"]:
            f = v["forced"]
            st = (f"FALLBACK to fixed {SH[int(v['policy']['model'])]} (forced routed setting {f['policy']['name']}: cal gap "
                  f"{f['cal_gap_pp']:+.2f} pp, predicted {f['predicted_saving_pct']:+.1f}%)")
        else:
            st = v["policy"]["name"]
        L.append(f"| {v['batch']} | {FAMILY_LABEL[v['family']]} | {v['objective']} | {st} | {v['cal_gap_pp']:+.2f} pp | "
                 f"{v['predicted_saving_pct']:+.1f}% |")
    return "\n".join(L)


def heldout_markdown(res, lock, names):
    sh = lambda v: ", ".join(f"{a} {100 * x:.0f}%" for a, x in zip(SH + ["own"], v) if x >= 0.005)
    L = [f"# Strengths router on the A40 ({res['gpu']})", "", res["label"] + ".", "",
         f"Bank: eight Stage A TensorRT FP16 engines, all resident (loads/evictions 0); routers: ResNet8x2 backbone (job 5 "
         f"checkpoint) + new heads, TensorRT FP16 engines. Timing: one request in flight, median of {res['repeats']} repeats "
         "over the whole test stream; accuracy CI = 95% bootstrap over requests; energy = NVML whole-GPU counter.", "",
         "Test accuracy: " + ", ".join(f"{k} {v:.2f}%" for k, v in res["fixed_accuracy"].items()), "",
         "## Calibration locks (router_calibration 2k)", "", lock_markdown(lock["locked"], names), "",
         "## Test set (follow-up): savings vs fixed ResNet101 on the same stream", "",
         "l = latency lock, e = energy lock; 'forced' rows are fallback cases shown anyway, not routing wins.", ""]
    for b in BATCHES:
        by = {}
        for t in res["timing"]:
            if t["batch"] == b:
                by.setdefault(t["arm"], []).append(t)
        med = {a: {k: float(np.median([r[k] for r in rs if r.get(k) is not None])) for k in
                   ("ms_per_image", "latency_p90_ms", "energy_mj_per_image") if any(r.get(k) is not None for r in rs)}
               for a, rs in by.items()}
        mism = {a: max(r.get("served_vs_offline_mismatch", 0) for r in rs) for a, rs in by.items()}
        ref = med.get(f"fixed {SH[names.index(REFERENCE)]}", {})
        sv = lambda a, k: (f"{100 * (1 - med[a][k] / ref[k]):+.1f}%" if a in med and k in med[a] and ref.get(k) else "-")
        L += [f"### B = {b}", "", "| arm | locks | accuracy | gap vs R101 [95% CI] | latency saving (ms/img) | p90 saving | "
              "energy saving | model shares | served != offline |", "|---|---|---|---|---|---|---|---|---|"]
        for o in [r for r in res["offline"] if r["batch"] == b]:
            L.append(f"| {o['arm']} | {', '.join(o['locks']) or '-'} | {o['accuracy']:.2f}% | {o['gap_pp']:+.2f} "
                     f"[{o['gap_ci'][0]:+.2f}, {o['gap_ci'][1]:+.2f}] | {sv(o['arm'], 'ms_per_image')} | "
                     f"{sv(o['arm'], 'latency_p90_ms')} | {sv(o['arm'], 'energy_mj_per_image')} | {sh(o['shares'])} | "
                     f"{mism.get(o['arm'], '-')} |")
        a = "router only (pairwise)"
        if a in med:
            L.append(f"| {a} | - | - | - | {sv(a, 'ms_per_image')} | {sv(a, 'latency_p90_ms')} | {sv(a, 'energy_mj_per_image')} | - | - |")
        L.append("")
    return "\n".join(L)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--phase", choices=("calibrate", "heldout"), required=True)
    p.add_argument("--stage-a", type=Path, required=True)
    p.add_argument("--base", type=Path, required=True)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--router", type=Path, required=True, help="job 5 ResNet8x2 checkpoint (resnet8w2-s42.pt)")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--draws", type=int, default=30)
    p.add_argument("--boot", type=int, default=1000)
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--min-seconds", type=float, default=3.0)
    p.add_argument("--warmup-seconds", type=float, default=0.5)
    p.add_argument("--cost-seconds", type=float, default=0.12)
    p.add_argument("--no-pad", dest="pad", action="store_false")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--allow-other-gpu", action="store_true")
    run(p.parse_args(argv))


if __name__ == "__main__":
    sys.exit(main())
