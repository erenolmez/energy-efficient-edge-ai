"""Job 3, per-request serving: the 8-way direct router (wide32+rank) end to end on the A40.

Router: hpc.a40_crossfit network "rank-wide32" (the PC screen's direct-wide32+rank, recipe in
router_tests_rank_recipe.md): native 32px input, P(classifier j right) for all eight classifiers,
raw probabilities (no calibration). Deploy copies are trained on all 5k router-pool images
(seeds 42/45/48); out-of-fold copies give the calibration scores.

Fixed rule (nothing tuned on accuracy), per request of B images (B = 1 is per-image routing):
  expected_j = sum over the request of P(j right)
  serve the request on the cheapest classifier j with expected_j >= expected_ResNet101 - margin * B
  margin = 0. "Cheapest" uses stage A's measured A40 pipeline cost at that B (latency or energy).

All eight TensorRT FP16 classifier engines from stage A stay resident, plus one TensorRT FP32
router engine. One request in flight, every request ends with its prediction read back.

Arms timed on the same request stream (per B in 1, 8, 16, 32, 64, 128):
  fixed-resnet101   H2D, GPU resize + normalize, ResNet101, class-ID readback (the reference)
  router            H2D, preprocess, router engine, rule on the GPU, model-ID readback (the host
                    needs it to pick the engine), chosen engine, class-ID readback
  router-grouped    the same work, but the router's own choices are re-ordered so equal models
                    run back to back: router - grouped = the per-request model-switching cost
  random-same-share no router; the router's choice multiset, randomly permuted over requests
  router-only       H2D, router, rule, model-ID readback, no classifier (absolute router cost)
  cascade (COMPARISON ONLY, not the thesis design; it uses classifier outputs): MobileNetV3
                    Large first, images whose max softmax is below the locked threshold (the
                    least-confident 25% of the calibration pool) re-run on ResNet101 as a sub-batch
Latency = per-request host wall time, median and p90; energy = NVML total-energy counter of the
UUID-matched GPU over each window (whole GPU), per image.

Phases:
  calibrate  development data only (router pool, 5k): accuracy, gap, same-share random lift and
             saves/losses from the OUT-OF-FOLD scores, the A40 timing with the deploy router, and
             lock.json (router engines, checkpoints, stage A engines, rule, cascade threshold,
             code hash). The test set is not opened.
  heldout    the official CIFAR-100 test set (10k), once, only with a valid lock: every locked
             file is hash-checked first. Accuracy comes from the predictions actually served.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time

import numpy as np

BATCHES = (1, 8, 16, 32, 64, 128)
OBJECTIVES = {"latency": "latency_ms", "energy": "energy_mj"}
REFERENCE = "resnet101"
ROUTER_NET = "rank-wide32"
ROUTER_FAMILY = "direct-wide32rank-4k"
SEEDS = (42, 45, 48)
TIMED_SEED = 42
MARGIN = 0.0
CASCADE_FIRST = "mobilenetv3_large"
CASCADE_SHARE = 0.25
MAX_BATCH = 128
SIZE = 128
PARITY_TOL = 1e-4
POOL_ROLES = ("router_train", "router_calibration")


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write(path, value):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=1, default=float) + "\n", encoding="utf-8")
    tmp.replace(path)


def log(**row):
    print(json.dumps(row, default=float), flush=True)


# ------------------------------------------------------------------ pure helpers (tested)

def rule_choice(prob, bt, cost, ref, margin=MARGIN):
    """prob: n x m P(right); bt: nb x B image indices; cost: m. One classifier per request: the
    cheapest j with sum_batch P_j >= sum_batch P_ref - margin * B."""
    s = prob[bt].sum(1)                                   # nb x m
    ok = s >= s[:, [ref]] - margin * bt.shape[1] - 1e-9
    return np.argmin(np.where(ok, np.asarray(cost, float)[None], np.inf), 1)


def cascade_escalate(conf, threshold):
    """True where the first model is not confident enough (re-run on ResNet101)."""
    return np.asarray(conf) < threshold


def make_stream(n, b, rng, groups=None):
    """Request batches of b images (b = 1: single requests): a shuffled stream, drawn within
    `groups` (cross-fit folds) when given, remainders dropped. Returns (nb x b indices, group per batch)."""
    if groups is None:
        perm = rng.permutation(n)
        k = len(perm) // b
        return perm[:k * b].reshape(k, b), np.zeros(k, int)
    parts, gid = [], []
    for g in np.unique(groups):
        idx = rng.permutation(np.flatnonzero(groups == g))
        k = len(idx) // b
        parts.append(idx[:k * b].reshape(k, b))
        gid.append(np.full(k, g))
    order = rng.permutation(sum(len(p) for p in parts))
    return np.concatenate(parts)[order], np.concatenate(gid)[order]


def evaluate(correct, bt, choice, ref, gid, cost=None, weights=None):
    """Accuracy and the same-share random mix for one batching. correct: m x n bool; choice: per
    batch. Random mix: the same multiset of choices permuted over the batches of each group
    (exact expectation). weights: optional per-batch bootstrap weights."""
    m = correct.shape[0]
    cb = correct[:, bt].sum(2)                          # m x nb right answers per batch and model
    w = np.ones(len(bt)) if weights is None else np.asarray(weights, float)
    k = np.arange(len(bt))
    got = cb[choice, k]
    rand = np.zeros(len(bt))
    for g in np.unique(gid):
        sel = gid == g
        share = np.bincount(choice[sel], minlength=m) / sel.sum()
        rand[sel] = share @ cb[:, sel]
    refc = cb[ref]
    r_ok, c_ok = correct[ref][bt], correct[choice[:, None], bt]
    saves = (c_ok & ~r_ok).sum(1)
    losses = (~c_ok & r_ok).sum(1)
    n = (w * bt.shape[1]).sum()
    out = dict(accuracy=100 * float((w * got).sum() / n), random_accuracy=100 * float((w * rand).sum() / n),
               ref_accuracy=100 * float((w * refc).sum() / n),
               saves_per_1000=1000 * float((w * saves).sum() / n), losses_per_1000=1000 * float((w * losses).sum() / n),
               shares=(np.bincount(choice, weights=w, minlength=m) / w.sum()).tolist())
    out["gap_pp"] = out["accuracy"] - out["ref_accuracy"]
    out["lift_pp"] = out["accuracy"] - out["random_accuracy"]
    if cost is not None:
        cost = np.asarray(cost, float)
        out["cost_saving_pct"] = 100 * float(1 - (w * cost[choice]).sum() / (w.sum() * cost[ref]))
    return out


def lift_ci(correct, bt, choice, ref, gid, rng, n_boot=1000):
    """95% Poisson-bootstrap interval of the lift over requests (choices fixed)."""
    vals = [evaluate(correct, bt, choice, ref, gid, weights=rng.poisson(1.0, len(bt)))["lift_pp"]
            for _ in range(n_boot)]
    return [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))]


def cascade_evaluate(correct, first, ref, esc, idx=None):
    """Accuracy of first-model-then-ResNet101 on the escalated images, and of random escalation
    at the same share (exact expectation)."""
    idx = np.arange(correct.shape[1]) if idx is None else np.asarray(idx)
    cf, cr, e = correct[first][idx], correct[ref][idx], np.asarray(esc)[idx]
    q = e.mean()
    acc = np.where(e, cr, cf).mean()
    rnd = (1 - q) * cf.mean() + q * cr.mean()
    return dict(accuracy=100 * float(acc), random_accuracy=100 * float(rnd), ref_accuracy=100 * float(cr.mean()),
                gap_pp=100 * float(acc - cr.mean()), lift_pp=100 * float(acc - rnd), escalated_share=float(q))


def grouped_sequence(choice, cost):
    """The same multiset of choices, cheapest model first, equal models back to back."""
    return np.asarray(sorted(choice.tolist(), key=lambda j: (cost[j], j)))


def summarize_times(times_s, energy_mj, images):
    t = np.asarray(times_s, float)
    return dict(requests=len(t), images=images, window_s=float(t.sum()),
                latency_ms=1000 * float(np.median(t)), latency_p90_ms=1000 * float(np.percentile(t, 90)),
                latency_mean_ms=1000 * float(t.mean()), ms_per_image=1000 * float(t.sum()) / images,
                energy_mj_per_image=None if energy_mj is None or energy_mj <= 0 else energy_mj / images)


def stage_a_costs(stage_a_costs_json, names, batches=BATCHES):
    rows = stage_a_costs_json["rows"]
    out = {o: {} for o in OBJECTIVES}
    for o, key in OBJECTIVES.items():
        for b in batches:
            row = {r["model"]: r[key] for r in rows if r["variant"] == "trt_fp16" and r["batch"] == b
                   and r.get(key) is not None}
            require(set(names) <= set(row), f"Stage A has no trt_fp16 {o} cost for every model at B={b}")
            out[o][b] = np.array([row[n] for n in names], float)
    return out


# ------------------------------------------------------------------ GPU run

def run(args):
    import torch
    from torch import nn
    import torch.nn.functional as F
    from torchvision.datasets import CIFAR100
    import tensorrt as trt
    import pynvml
    import inspect

    from hpc.a40_engines import match_device
    from hpc.a40_crossfit import router_model
    from hpc.clean_protocol import validate_split
    from hpc.scratch_recipes import make_plan

    heldout = args.phase == "heldout"
    require(os.environ.get("SLURM_JOB_ID"), "Run on a Slurm allocation, not a login node")
    require(torch.cuda.is_available(), "The serving benchmark needs the A40")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    gpu = torch.cuda.get_device_name(0)
    require("A40" in gpu or args.allow_other_gpu, f"Expected an A40, got {gpu}")
    out = args.output
    require(not out.exists(), f"{out} exists; give a new --output (each phase runs once)")
    code_sha = sha256(Path(__file__))

    # ---- inputs and, for heldout, the lock
    stage_a = args.stage_a
    engines_json = json.loads((stage_a / "engines.json").read_text())
    names = [m["model"] for m in engines_json["engines"]]
    require(len(names) == 8 and REFERENCE in names and CASCADE_FIRST in names, "Stage A must hold all eight engines")
    require(engines_json["device"]["name"] == gpu, "GPU model differs from stage A")
    ref, first = names.index(REFERENCE), names.index(CASCADE_FIRST)
    costs_json = json.loads((stage_a / "costs_pipeline.json").read_text())
    require(costs_json["meta"]["test_evaluated"] is False, "Stage A cost file is not test-free")
    costs = stage_a_costs(costs_json, names)
    cf = args.crossfit
    deploy = {s: cf / "deploy" / f"{ROUTER_NET}-s{s}.pt" for s in SEEDS}
    require(all(p.exists() for p in deploy.values()), f"Deploy routers missing in {cf / 'deploy'}")
    lock = None
    if heldout:
        lock = json.loads(args.lock.read_text())
        require(lock.get("phase") == "calibration" and lock.get("test_evaluated") is False, "Not a calibration lock")
        for path, digest in lock["files"].items():
            require(sha256(path) == digest, f"Locked file changed: {path}")
        require(lock["code_sha256"] == code_sha, "hpc/a40_serving.py changed since the lock")
        require(lock["margin"] == MARGIN and lock["batches"] == list(BATCHES), "Rule differs from the lock")
    out.mkdir(parents=True)
    (out / "engines").mkdir()

    split = json.loads((args.base / "split_seed42.json").read_text())
    plan = make_plan()
    mean, std = plan["normalization_mean"], plan["normalization_std"]
    if heldout:
        ds = CIFAR100(args.data, train=False, download=False)
        require(len(ds) == 10000, "Expected the official 10k CIFAR-100 test set")
        images, labels = np.ascontiguousarray(ds.data), np.asarray(ds.targets, int)
        groups, img_index = None, np.arange(len(labels))
    else:
        ds = CIFAR100(args.data, train=True, download=False)  # never the test set here
        validate_split(split, ds.targets)
        pool = np.concatenate([np.asarray(split["indices"][r]) for r in POOL_ROLES])
        sc0 = np.load(cf / "scores" / f"{ROUTER_FAMILY}-s{SEEDS[0]}.npz", allow_pickle=False)
        require(np.array_equal(np.sort(sc0["index"]), np.sort(pool)), "Score files do not cover the 5k pool")
        img_index = np.asarray(sc0["index"])
        images = np.ascontiguousarray(ds.data[img_index])
        labels = np.asarray(ds.targets, int)[img_index]
        groups = np.asarray(sc0["fold"], int)
    n = len(labels)
    log(event="data", phase=args.phase, images=n, test=heldout)

    # ---- device and NVML
    pynvml.nvmlInit()
    props = torch.cuda.get_device_properties(0)
    devices = [(i, pynvml.nvmlDeviceGetUUID(h), pynvml.nvmlDeviceGetPciInfo(h).busId)
               for i in range(pynvml.nvmlDeviceGetCount()) for h in [pynvml.nvmlDeviceGetHandleByIndex(i)]]
    nvml_index, method = match_device(devices, getattr(props, "uuid", None))
    handle = pynvml.nvmlDeviceGetHandleByIndex(nvml_index)
    energy = lambda: pynvml.nvmlDeviceGetTotalEnergyConsumption(handle)

    logger = trt.Logger(trt.Logger.WARNING)
    stream = torch.cuda.Stream()
    ALLOC = getattr(trt, "ExecutionContextAllocationStrategy", None)
    if ALLOC is not None and not hasattr(ALLOC, "ON_PROFILE_CHANGE"):
        ALLOC = None

    class Engine:
        """Deserialized engine, one context per optimization profile (static sizes + dynamic)."""
        def __init__(self, blob, profiles, out_cols):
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

    # ---- classifier engines (stage A, hash-checked)
    clf, files = {}, {}
    for m in engines_json["engines"]:
        p = Path(m["engine"])
        require(sha256(p) == m["engine_sha256"], f"Stage A engine changed: {p}")
        files[str(p)] = m["engine_sha256"]
        clf[m["model"]] = Engine(p.read_bytes(), [tuple(x) for x in m["profiles"]], 100)
    log(event="classifier_engines", models=names)

    mu = torch.tensor(mean, device="cuda").view(1, 3, 1, 1)
    sd = torch.tensor(std, device="cuda").view(1, 3, 1, 1)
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

    # ---- router engines (TensorRT FP32, static profile per request size), parity-checked
    class Router(nn.Module):
        def __init__(self, net, perm):
            super().__init__()
            self.net = net
            self.register_buffer("perm", torch.as_tensor(perm, dtype=torch.long))

        def forward(self, x):
            return self.net["correct"](self.net["encoder"](x)).sigmoid().index_select(1, self.perm)

    export_kw = dict(input_names=["input"], output_names=["prob"], opset_version=17,
                     dynamic_axes={"input": {0: "batch"}, "prob": {0: "batch"}})
    if "dynamo" in inspect.signature(torch.onnx.export).parameters:
        export_kw["dynamo"] = False
    host_all = torch.from_numpy(images).pin_memory()
    routers, wrappers, router_manifest = {}, {}, []
    for s in SEEDS:
        ck = torch.load(deploy[s], map_location="cpu", weights_only=False)
        meta = ck["meta"]
        require(meta["task"] == "rank" and meta["architecture"] == "wide32" and meta["images"] == 5000,
                f"Unexpected deploy router {deploy[s]}: {meta.get('task')} {meta.get('architecture')} {meta.get('images')}")
        cols = meta.get("columns") or []
        require(sorted(cols) == sorted(names), "Deploy router lacks its column order")
        net = router_model("wide32", "rank")
        net.load_state_dict(ck["state"], strict=True)
        wrap = Router(net, [cols.index(nm) for nm in names]).cuda().eval()
        wrappers[s] = wrap
        if heldout:
            eng_path = Path(lock["router_engines"][str(s)])
        else:
            onnx_path, eng_path = out / "engines" / f"router-s{s}.onnx", out / "engines" / f"router-s{s}.engine"
            with torch.no_grad():
                torch.onnx.export(wrap, torch.zeros(1, 3, 32, 32, device="cuda"), str(onnx_path), **export_kw)
            builder = trt.Builder(logger)
            network = builder.create_network(0)
            parser = trt.OnnxParser(network, logger)
            require(parser.parse(onnx_path.read_bytes()),
                    "\n".join(str(parser.get_error(i)) for i in range(parser.num_errors)))
            config = builder.create_builder_config()
            config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 256 * 1024 ** 2)
            config.clear_flag(trt.BuilderFlag.TF32)
            for b in BATCHES:
                prof = builder.create_optimization_profile()
                prof.set_shape("input", (b, 3, 32, 32), (b, 3, 32, 32), (b, 3, 32, 32))
                config.add_optimization_profile(prof)
            blob = builder.build_serialized_network(network, config)
            require(blob is not None, f"Router engine build failed (seed {s})")
            eng_path.write_bytes(bytes(blob))
            del builder, network, parser, config, blob
        routers[s] = Engine(eng_path.read_bytes(), [(b, b, b) for b in BATCHES], 8)
        worst = 0.0
        with torch.inference_mode(), torch.cuda.stream(stream):
            for b in BATCHES:
                raw = raw_dev[:b]
                raw.copy_(host_all[:b], non_blocking=True)
                x = prep32(raw)
                got = routers[s](x).clone()
                worst = max(worst, float((got - wrap(x)).abs().max()))
            stream.synchronize()
        require(worst < PARITY_TOL, f"Router engine parity failed (seed {s}): {worst}")
        router_manifest.append(dict(seed=s, checkpoint=str(deploy[s]), checkpoint_sha256=sha256(deploy[s]),
                                    engine=str(eng_path), engine_sha256=sha256(eng_path), parity_max_abs_error=worst))
        log(event="router_engine", **router_manifest[-1])

    # ---- one pass over the images: classifier predictions, MNv3-L confidence, deploy router scores
    preds = np.zeros((8, n), np.int64)
    conf = np.zeros(n)
    dscore = {s: np.zeros((n, 8)) for s in SEEDS}
    with torch.inference_mode(), torch.cuda.stream(stream):
        for a in range(0, n, MAX_BATCH):
            h = host_all[a:a + MAX_BATCH]
            raw = raw_dev[:len(h)]
            raw.copy_(h, non_blocking=True)
            x = prep128(raw)
            for j, nm in enumerate(names):
                lg = clf[nm](x)
                preds[j, a:a + len(h)] = lg.argmax(1).cpu().numpy()
                if j == first:
                    conf[a:a + len(h)] = lg.float().softmax(1).max(1).values.cpu().numpy()
            x32 = prep32(raw)
            for s in SEEDS:
                dscore[s][a:a + len(h)] = routers[s](x32).cpu().numpy()
        stream.synchronize()
    correct = preds == labels[None]
    if not heldout:
        sa = np.load(stage_a / "predictions.npz", allow_pickle=False)
        pos = {int(k): i for i, k in enumerate(sa["index"])}
        rows = np.array([pos[int(k)] for k in img_index])
        require([str(x) for x in sa["models"]] == names, "Stage A prediction order differs from its engines")
        agree = (preds == sa["pred_trt_fp16_gpu"][:, rows]).mean(1)
        require(agree.min() >= 0.995, f"Engine predictions differ from stage A: {dict(zip(names, agree))}")
        log(event="stage_a_agreement", **dict(zip(names, agree.tolist())))
        threshold = float(np.quantile(conf, CASCADE_SHARE))  # label-free, locked
    else:
        threshold = float(lock["cascade_threshold"])
    log(event="accuracy_fixed", **{nm: 100 * float(c.mean()) for nm, c in zip(names, correct)})

    # ---- offline evaluation: all seeds, every B, both objectives
    if heldout:
        evals = {s: dscore[s] for s in SEEDS}
        score_label = "deploy routers (trained on the 5k pool) on the held-out test set"
    else:
        evals = {}
        for s in SEEDS:
            z = np.load(cf / "scores" / f"{ROUTER_FAMILY}-s{s}.npz", allow_pickle=False)
            require(np.array_equal(z["index"], img_index), "Score files disagree on the image order")
            require([str(x) for x in z["models"]] == names, "Score file column order differs from stage A")
            evals[s] = z["correct_prob"].astype(float)
        score_label = "out-of-fold cross-fit scores on the 5k router pool (calibration)"
    rng = np.random.default_rng(args.seed)
    offline = []
    esc_all = cascade_escalate(conf, threshold)
    for b in BATCHES:
        draws = [make_stream(n, b, rng, groups) for _ in range(1 if b == 1 else args.draws)]
        for objective in OBJECTIVES:
            c = costs[objective][b]
            for s in SEEDS:
                res = []
                for bt, gid in draws:
                    ch = rule_choice(evals[s], bt, c, ref)
                    res.append(evaluate(correct, bt, ch, ref, gid, c))
                bt0, gid0 = draws[0]
                ch0 = rule_choice(evals[s], bt0, c, ref)
                row = dict(batch=b, objective=objective, seed=s, draws=len(draws),
                           **{k: float(np.mean([r[k] for r in res])) for k in res[0] if k != "shares"},
                           shares=np.mean([r["shares"] for r in res], 0).tolist(),
                           lift_ci_first_draw=lift_ci(correct, bt0, ch0, ref, gid0, rng, args.boot))
                offline.append(row)
                log(event="offline", **row)
        cas = cascade_evaluate(correct, first, ref, esc_all)
        offline.append(dict(batch=b, objective="-", seed=None, arm="cascade (comparison)", threshold=threshold, **cas))

    # ---- timing on the A40: one stream per B (first draw), timed seed's deploy router
    timing = []
    cvec = {(o, b): torch.as_tensor(costs[o][b], device="cuda", dtype=torch.float32) for o in OBJECTIVES for b in BATCHES}
    choice_host = torch.empty(1, dtype=torch.int64, pin_memory=True)
    ids_host = torch.empty(MAX_BATCH, dtype=torch.int64, pin_memory=True)
    rt = routers[TIMED_SEED]
    R101, FIRST = clf[REFERENCE], clf[CASCADE_FIRST]
    stream_rng = np.random.default_rng(args.seed + 1)
    for b in BATCHES:
        bt, _ = make_stream(n, b, stream_rng, None)
        nb = len(bt)
        host = torch.from_numpy(np.ascontiguousarray(images[bt.reshape(-1)])).pin_memory()
        lab = labels[bt]
        live_choice = {o: rule_choice(dscore[TIMED_SEED], bt, costs[o][b], ref) for o in OBJECTIVES}
        objs = ["latency"] + (["energy"] if not np.array_equal(live_choice["latency"], live_choice["energy"]) else [])
        seqs = {}
        for o in objs:
            seqs[("grouped", o)] = grouped_sequence(live_choice[o], costs[o][b])
            seqs[("random", o)] = np.random.default_rng([args.seed, b]).permutation(live_choice[o])

        def load(i):
            raw = raw_dev[:b]
            raw.copy_(host[i * b:(i + 1) * b], non_blocking=True)
            return raw

        def finish(logits_or_ids, is_ids=False):
            ids_host[:b].copy_(logits_or_ids if is_ids else logits_or_ids.argmax(1), non_blocking=True)
            stream.synchronize()
            return ids_host[:b].numpy().copy()

        def route(raw, o):
            p = rt(prep32(raw))
            s_ = p.sum(0)
            ok = s_ >= s_[ref] - MARGIN * b - 1e-6
            choice_host.copy_(torch.where(ok, cvec[(o, b)], torch.full_like(cvec[(o, b)], float("inf"))).argmin().view(1),
                              non_blocking=True)

        def arm_fixed(i):
            raw = load(i)
            return finish(R101(prep128(raw))), ref

        def make_router(o, mode):
            seq = seqs.get((mode, o))

            def step(i):
                raw = load(i)
                x = prep128(raw)
                route(raw, o)
                stream.synchronize()
                j = int(choice_host[0]) if mode == "live" else int(seq[i])
                return finish(clf[names[j]](x)), int(choice_host[0])
            return step

        def make_random(o):
            seq = seqs[("random", o)]

            def step(i):
                raw = load(i)
                j = int(seq[i])
                return finish(clf[names[j]](prep128(raw))), j
            return step

        def arm_router_only(i):
            raw = load(i)
            route(raw, "latency")
            stream.synchronize()
            return None, int(choice_host[0])

        def arm_cascade(i):
            raw = load(i)
            x = prep128(raw)
            lg = FIRST(x)
            cm, pred = lg.float().softmax(1).max(1)
            idx = torch.nonzero(cm < threshold).flatten()  # synchronizes: the host needs the count
            if idx.numel():
                sub = x.index_select(0, idx).contiguous()
                pred.index_copy_(0, idx, R101(sub).argmax(1))
            return finish(pred, is_ids=True), int(idx.numel())

        arms = {"fixed-resnet101": arm_fixed, "router-only": arm_router_only, "cascade (comparison)": arm_cascade}
        for o in objs:
            sfx = "" if len(objs) == 1 else f" [{o} order]"
            arms["router" + sfx] = make_router(o, "live")
            arms["router-grouped" + sfx] = make_router(o, "grouped")
            arms["random-same-share" + sfx] = make_random(o)

        def measure(name, step):
            with torch.inference_mode(), torch.cuda.stream(stream):
                t_end = time.perf_counter() + args.warmup_seconds
                i = 0
                while time.perf_counter() < t_end:
                    step(i % nb)
                    i += 1
                times, extra, preds_live = [], [], np.full((nb, b), -1)
                e0, start = energy(), time.perf_counter()
                k = 0
                while k < nb or time.perf_counter() - start < args.min_seconds:
                    t0 = time.perf_counter()
                    got, info = step(k % nb)
                    times.append(time.perf_counter() - t0)
                    if k < nb:
                        extra.append(info)
                        if got is not None:
                            preds_live[k] = got
                    k += 1
                e1 = energy()
            row = summarize_times(times, e1 - e0, b * len(times))
            if (preds_live >= 0).all():
                row["served_accuracy"] = 100 * float((preds_live == lab).mean())
            if name.startswith("router") and name != "router-only":
                ch = np.asarray(extra)
                row["shares"] = (np.bincount(ch, minlength=8) / len(ch)).tolist()
            if name.startswith("router") and "grouped" not in name and name != "router-only":
                o = "energy" if "energy order" in name else "latency"
                row["choice_mismatches_vs_offline"] = int((np.asarray(extra) != live_choice[o]).sum())
                row["switches_per_request"] = float((np.diff(np.asarray(extra)) != 0).mean()) if nb > 1 else 0.0
            if name.startswith("cascade"):
                row["escalated_share"] = float(np.sum(extra) / (nb * b))
            return row

        for rep in range(args.repeats):
            names_order = list(arms)
            np.random.default_rng([args.seed, b, rep]).shuffle(names_order)
            for name in names_order:
                r = dict(batch=b, arm=name, repeat=rep, **measure(name, arms[name]))
                timing.append(r)
                log(event="timing", **{k: v for k, v in r.items() if k != "shares"})
        write(out / f"serving_{args.phase}_partial.json", dict(timing=timing))

    # ---- aggregate timing (median over repeats) and savings vs fixed ResNet101
    agg = []
    for b in BATCHES:
        arms_b = sorted({t["arm"] for t in timing if t["batch"] == b})
        refrow = None
        rows_b = []
        for a in arms_b:
            rs = [t for t in timing if t["batch"] == b and t["arm"] == a]
            med = {k: float(np.median([r[k] for r in rs if r.get(k) is not None]))
                   for k in ("latency_ms", "latency_p90_ms", "ms_per_image", "energy_mj_per_image", "served_accuracy")
                   if any(r.get(k) is not None for r in rs)}
            row = dict(batch=b, arm=a, repeats=len(rs), **med,
                       **{k: rs[0][k] for k in ("shares", "escalated_share", "choice_mismatches_vs_offline",
                                                "switches_per_request") if k in rs[0]})
            rows_b.append(row)
            if a == "fixed-resnet101":
                refrow = row
        for row in rows_b:
            row["latency_saving_pct"] = 100 * (1 - row["ms_per_image"] / refrow["ms_per_image"])
            if row.get("energy_mj_per_image") and refrow.get("energy_mj_per_image"):
                row["energy_saving_pct"] = 100 * (1 - row["energy_mj_per_image"] / refrow["energy_mj_per_image"])
        by = {r["arm"]: r for r in rows_b}
        for sfx in ("", " [latency order]", " [energy order]"):
            if "router" + sfx in by:
                rr, gg, nn_ = by["router" + sfx], by["router-grouped" + sfx], by["random-same-share" + sfx]
                rr["switching_ms_per_request"] = rr["latency_ms"] - gg["latency_ms"]
                rr["router_overhead_ms_per_request"] = rr["latency_ms"] - nn_["latency_ms"]
                if rr.get("energy_mj_per_image") and gg.get("energy_mj_per_image"):
                    rr["switching_mj_per_image"] = rr["energy_mj_per_image"] - gg["energy_mj_per_image"]
                    rr["router_overhead_mj_per_image"] = rr["energy_mj_per_image"] - nn_["energy_mj_per_image"]
        agg += rows_b

    label = ("HELD-OUT: official CIFAR-100 test set (10k), locked rule and routers" if heldout else
             "CALIBRATION: 5k router pool, out-of-fold scores for accuracy; test not opened")
    result = dict(label=label, phase=args.phase, test_evaluated=heldout, gpu=gpu, nvml_match=method,
                  job=os.environ.get("SLURM_JOB_ID"), code_sha256=code_sha, scores=score_label,
                  rule=dict(margin=MARGIN, router=ROUTER_NET, probabilities="raw", objective_costs="stage A trt_fp16 pipeline"),
                  cascade=dict(first=CASCADE_FIRST, share=CASCADE_SHARE, threshold=threshold, label="comparison only"),
                  models=names, fixed_accuracy={nm: 100 * float(c.mean()) for nm, c in zip(names, correct)},
                  routers=router_manifest, offline=offline, timing=agg, timing_raw=timing,
                  stage_a_costs={o: {str(b): v.tolist() for b, v in by_b.items()} for o, by_b in costs.items()})
    write(out / f"serving_{args.phase}.json", result)
    (out / f"serving_{args.phase}.md").write_text(markdown(result) + "\n")
    (out / f"serving_{args.phase}_partial.json").unlink(missing_ok=True)
    if not heldout:
        locked = {str(p): d for p, d in files.items()}
        locked.update({m["checkpoint"]: m["checkpoint_sha256"] for m in router_manifest})
        locked.update({m["engine"]: m["engine_sha256"] for m in router_manifest})
        write(out / "lock.json", dict(phase="calibration", test_evaluated=False, code_sha256=code_sha, margin=MARGIN,
                                      batches=list(BATCHES), router=ROUTER_NET, seeds=list(SEEDS), timed_seed=TIMED_SEED,
                                      cascade_threshold=threshold, cascade_first=CASCADE_FIRST, cascade_share=CASCADE_SHARE,
                                      router_engines={str(m["seed"]): m["engine"] for m in router_manifest},
                                      files=locked, job=os.environ.get("SLURM_JOB_ID"),
                                      note="Everything the held-out run uses is fixed here; nothing is tuned on it."))
    print(markdown(result), flush=True)


def markdown(res):
    names = res["models"]
    short = {"resnet18": "R18", "resnet34": "R34", "resnet50": "R50", "resnet101": "R101", "mobilenetv3_small": "MNv3-S",
             "mobilenetv3_large": "MNv3-L", "efficientnet_b0": "EffB0", "shufflenetv2_x1_0": "Shuf"}
    sh = lambda v: ", ".join(f"{short.get(nm, nm)} {100 * x:.0f}%" for nm, x in zip(names, v) if x >= 0.005)
    L = [f"# Per-request 8-way router (wide32+rank, raw, margin 0) on the A40: {res['phase']}", "",
         res["label"] + ".", "",
         f"Accuracy rows use {res['scores']}. Lift = accuracy minus the same-share random mix (the router's own "
         "model shares, permuted over requests). Saves / losses = images ResNet101 gets wrong and the chosen model "
         "right, and the reverse. Timing = measured on the A40, one request in flight, all eight engines resident, "
         "router cost and model switches included.", "",
         "## Accuracy (median over seeds 42/45/48; lift CI from the first draw of each seed)", "",
         "| B | cost order | accuracy | gap vs R101 | lift vs random [CI range] | saves / losses per 1000 | "
         "est. saving (stage A costs, router not charged) | shares |",
         "|---|---|---|---|---|---|---|---|"]
    for b in BATCHES:
        for o in OBJECTIVES:
            rs = [r for r in res["offline"] if r["batch"] == b and r["objective"] == o]
            if not rs:
                continue
            med = lambda k: float(np.median([r[k] for r in rs]))
            lo = min(r["lift_ci_first_draw"][0] for r in rs)
            hi = max(r["lift_ci_first_draw"][1] for r in rs)
            L.append(f"| {b} | {o} | {med('accuracy'):.2f}% | {med('gap_pp'):+.2f} pp | {med('lift_pp'):+.2f} pp "
                     f"[{lo:+.2f}, {hi:+.2f}] | {med('saves_per_1000'):.0f} / {med('losses_per_1000'):.0f} | {med('cost_saving_pct'):+.1f}% | "
                     f"{sh(np.median([r['shares'] for r in rs], 0))} |")
    cas = next(r for r in res["offline"] if r.get("arm"))
    L += ["", f"Cascade (comparison only, uses classifier outputs): MNv3-L first, {100 * cas['escalated_share']:.0f}% "
              f"escalated to R101 (threshold {cas['threshold']:.3f}): {cas['accuracy']:.2f}% "
              f"({cas['gap_pp']:+.2f} pp vs R101, {cas['lift_pp']:+.2f} pp vs random escalation at the same share).", "",
          "## A40 serving (median over repeats; savings vs fixed ResNet101 on the same stream)", "",
          "| B | arm | latency / request (p90) | ms / image | mJ / image | latency saving | energy saving | "
          "served accuracy | switching | router overhead | shares |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in res["timing"]:
        e = r.get("energy_mj_per_image")
        cells = [str(r["batch"]), r["arm"], f"{r['latency_ms']:.3f} ({r['latency_p90_ms']:.3f}) ms", f"{r['ms_per_image']:.4f}",
                 "-" if e is None else f"{e:.2f}", f"{r['latency_saving_pct']:+.1f}%",
                 f"{r['energy_saving_pct']:+.1f}%" if "energy_saving_pct" in r else "-",
                 f"{r['served_accuracy']:.2f}%" if "served_accuracy" in r else "-"]
        sw = "-"
        if "switching_ms_per_request" in r:
            sw = f"{r['switching_ms_per_request']:+.3f} ms"
            if "switching_mj_per_image" in r:
                sw += f", {r['switching_mj_per_image']:+.2f} mJ/img"
        ov = f"{r['router_overhead_ms_per_request']:+.3f} ms" if "router_overhead_ms_per_request" in r else "-"
        if "shares" in r:
            mix = sh(r["shares"])
        elif "escalated_share" in r:
            mix = f"{100 * r['escalated_share']:.0f}% escalated"
        else:
            mix = "-"
        L.append("| " + " | ".join(cells + [sw, ov, mix]) + " |")
    if res["phase"] == "calibrate":
        L += ["", "Served accuracy in calibration uses the deploy routers, which were trained on these 5k images "
                  "(in-sample); use the out-of-fold accuracy table above. Held-out served accuracy is the real one."]
    return "\n".join(L)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--phase", choices=("calibrate", "heldout"), required=True)
    p.add_argument("--stage-a", type=Path, required=True)
    p.add_argument("--crossfit", type=Path, required=True, help="hpc.a40_crossfit output with --nets rank-wide32")
    p.add_argument("--base", type=Path, required=True)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--lock", type=Path, help="heldout: the calibration run's lock.json")
    p.add_argument("--draws", type=int, default=30, help="shuffled batchings per B for the accuracy table")
    p.add_argument("--boot", type=int, default=1000)
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--min-seconds", type=float, default=4.0)
    p.add_argument("--warmup-seconds", type=float, default=1.0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--allow-other-gpu", action="store_true")
    args = p.parse_args(argv)
    require(args.phase == "calibrate" or args.lock is not None, "--phase heldout needs --lock")
    run(args)


if __name__ == "__main__":
    sys.exit(main())
