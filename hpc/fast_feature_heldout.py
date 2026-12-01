"""Held-out test of the compact-logistic feature router on the A40 (official CIFAR-100 test, 10k).

The router and its rule are locked before the test set is opened; nothing is tuned on test.

Router: feat-compact-logistic-4k (winner of the pre-registered selection in
fast_feature_routers_v1/policy_pool5k). 46 compact hand-made features computed on the GPU
(hpc.gpu_features), one L2 logistic regression per classifier. The deploy copy is fitted on all
5k router-pool images (router-train + router-calibration; classifier-validation never used), the
same recipe as the cross-fit copies that produced the calibration scores.

Rule (whole batch, one classifier per request), per objective (latency | energy) and batch size B:
  choose argmax_j  mean_{i in request} P(j right)_i - lam * cost_j(B) / cost_ResNet101(B)
with lam and the ROUTE / FALLBACK decision read from the a40_policy locks on the 5k pool:
  shuffled stream  <- --policy           (policy_pool5k/policy.json)
  coherent4 stream <- --policy-coherent  (policy_pool5k_coherent4/policy.json; 4 classes per request)
A FALLBACK cell deploys fixed ResNet101 (no router).

Everything is written to <output>/lock.json (lam table, deploy model hash, engine hashes, code
hash) BEFORE the test file is read.

Accuracy: predictions of the stage A TensorRT FP16 engines on the test images, over --draws request
streams per B, with the same-share random mix (the router's choices permuted over the requests:
lift = selection skill) and a Poisson bootstrap CI over requests.
Cost, measured on the A40 for one stream per B (all eight engines resident, one request in flight,
every request ends with its class IDs on the host):
  fixed-resnet101  H2D, GPU resize/normalize, ResNet101, class-ID readback (reference)
  router           H2D, router CUDA graph (features, logistic, batch mean), rule, model-ID
                   readback, preprocess, chosen engine, class-ID readback
  random-same-share  the router's choices permuted over the requests, no router
  router-only      H2D, router graph, rule, model-ID readback
Latency = per-request wall time (median), energy = NVML total-energy counter of the UUID-matched
GPU over each window (whole GPU, incl. idle), per image. Windows are repeated until --min-seconds.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import time

import numpy as np

BATCHES = (8, 16, 32, 64, 128)
OBJECTIVES = {"latency": "latency_ms", "energy": "energy_mj"}
STREAMS = {"shuffled": None, "coherent4": 4}
ROUTER = "feat-compact-logistic-4k"
REFERENCE = "resnet101"
POOL_ROLES = ("router_train", "router_calibration")
MAX_BATCH = 128
SIZE = 128


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def log(**row):
    print(json.dumps(row, default=float), flush=True)


# ------------------------------------------------------------------ pure helpers (tested)

def locked_cells(policy, router=ROUTER, batches=BATCHES):
    """{(objective, B): dict(decision, lam)} for one router from an a40_policy policy.json."""
    out = {}
    for o in OBJECTIVES:
        for b in batches:
            cell = policy["locked"].get(f"{router}|{o}|{b}")
            if cell is None:  # B could not be formed in the lock (coherent streams): no routing
                out[(o, b)] = dict(decision="fallback", lam=None, reason="not locked at this B")
                continue
            out[(o, b)] = dict(decision=cell["decision"], lam=cell.get("lam"), reason=cell.get("reason"),
                               calibration_accuracy=cell.get("calibration_accuracy"),
                               calibration_saving_pct=cell.get("calibration_saving_pct"))
    return out


def choose(mean_prob, lam, cost_b, ref):
    """mean_prob: n_requests x m. One classifier per request, the a40_policy rule."""
    norm = np.asarray(cost_b, float) / float(cost_b[ref])
    return np.argmax(np.asarray(mean_prob) - lam * norm[None], axis=1)


def evaluate(correct, bt, choice, ref, cost=None, weights=None):
    """Accuracy, same-share random mix (exact expectation), gap and lift for one request stream."""
    m = correct.shape[0]
    cb = correct[:, bt].sum(2)                     # m x nb right answers per request and model
    w = np.ones(len(bt)) if weights is None else np.asarray(weights, float)
    k = np.arange(len(bt))
    share = np.bincount(choice, minlength=m) / len(choice)
    n = (w * bt.shape[1]).sum()
    out = dict(accuracy=100 * float((w * cb[choice, k]).sum() / n),
               random_accuracy=100 * float((w * (share @ cb)).sum() / n),
               ref_accuracy=100 * float((w * cb[ref]).sum() / n),
               shares=share.tolist())
    out["gap_pp"] = out["accuracy"] - out["ref_accuracy"]
    out["lift_pp"] = out["accuracy"] - out["random_accuracy"]
    if cost is not None:
        cost = np.asarray(cost, float)
        out["accounted_saving_pct"] = 100 * float(1 - cost[choice].mean() / cost[ref])
    return out


def lift_ci(correct, bt, choice, ref, rng, n_boot=1000):
    vals = [evaluate(correct, bt, choice, ref, weights=rng.poisson(1.0, len(bt)))["lift_pp"] for _ in range(n_boot)]
    return [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))]


def load_cifar_test(data):
    """Native 32x32 uint8 RGB (10000, 32, 32, 3) and fine labels from cifar-100-python/test."""
    import pickle
    with open(Path(data) / "cifar-100-python" / "test", "rb") as f:
        d = pickle.load(f, encoding="bytes")
    x = np.asarray(d[b"data"], dtype=np.uint8).reshape(-1, 3, 32, 32).transpose(0, 2, 3, 1)
    return np.ascontiguousarray(x), np.asarray(d[b"fine_labels"], dtype=np.int64)


def stage_a_costs(costs_json, names):
    out = {o: {} for o in OBJECTIVES}
    for o, key in OBJECTIVES.items():
        for b in BATCHES:
            row = {r["model"]: r[key] for r in costs_json["rows"] if r["variant"] == "trt_fp16" and r["batch"] == b
                   and r.get(key) is not None}
            require(set(names) <= set(row), f"Stage A has no trt_fp16 {o} cost for every model at B={b}")
            out[o][b] = np.array([row[n] for n in names], float)
    return out


# ------------------------------------------------------------------ lock (no test data)

def build_lock(args, dev):
    """Deploy router fitted on the 5k pool and the locked lam table. Never touches the test set."""
    import torch
    from hpc import gpu_features as gf
    from hpc.feature_router_ablation import load_evidence
    from hpc.gpu_feature_routers import LogisticGPU, fit_logistic

    sa = np.load(args.stage_a / "predictions.npz", allow_pickle=False)
    names = [str(m) for m in sa["models"]]
    ev = load_evidence(args.base, args.evidence, args.data)
    require(sorted(names) == sorted(ev["names"]), "Stage A and evidence models differ")
    ids = {k: np.asarray(v) for k, v in ev["split"]["indices"].items()}
    pool = np.concatenate([ids[r] for r in POOL_ROLES])
    require(not np.intersect1d(pool, ids["classifier_validation"]).size, "Pool overlaps classifier-validation")
    y = ev["correct"][:, [ev["names"].index(n) for n in names]][pool].astype(np.float32)  # stage A order
    feats = []
    with torch.inference_mode():
        for ch in np.array_split(pool, max(1, len(pool) // 128)):
            feats.append(gf.compact_texture(torch.as_tensor(ev["images"][ch], device=dev), texture=False)[0].cpu().numpy())
    x = np.concatenate(feats)
    heads = fit_logistic(x, y)
    lg = LogisticGPU(heads, dev)
    with torch.inference_mode():
        gpu_p = lg(torch.as_tensor(x, device=dev)).cpu().numpy()
    cpu_p = np.column_stack([h.predict_proba(x)[:, 1] for h in heads])
    port = float(np.abs(gpu_p - cpu_p).max())
    require(port < 1e-4, f"GPU logistic differs from sklearn: {port}")
    params = dict(mean=np.array([h[0].mean_ for h in heads]), scale=np.array([h[0].scale_ for h in heads]),
                  coef=np.array([h[-1].coef_[0] for h in heads]), intercept=np.array([h[-1].intercept_[0] for h in heads]))

    cells = {}
    for stream, path in (("shuffled", args.policy), ("coherent4", args.policy_coherent)):
        pol = json.loads(path.read_text())
        require("test" not in " ".join(pol["meta"].get("roles", [])), f"{path} was locked on test data")
        require(list(pol["meta"]["roles"]) == list(POOL_ROLES), f"{path} is not locked on the 5k pool")
        want = "shuffled" if STREAMS[stream] is None else f"class-coherent ({STREAMS[stream]} classes per batch)"
        require(pol["meta"]["batches"] == want, f"{path}: expected {want} batches, found {pol['meta']['batches']}")
        for (o, b), c in locked_cells(pol).items():
            cells[f"{stream}|{o}|{b}"] = c
    sc = np.load(args.scores, allow_pickle=False)
    rcost = {o: dict(zip(sc["router_cost_batches"].tolist(), sc[k].tolist()))
             for o, k in (("latency", "router_latency_ms"), ("energy", "router_energy_mj"))}
    return dict(names=names, pool_size=len(pool), heads=heads, lg=lg, params=params, port_check=port,
                cells=cells, router_cost_calibration=rcost, pool_images=ev["images"][pool[:512]], pool_index=pool[:512])


# ------------------------------------------------------------------ A40 run

def run(args):
    import torch
    import torch.nn.functional as F
    from hpc import gpu_features as gf
    from hpc.scratch_recipes import make_plan

    dev = torch.device(args.device)
    if args.dry_run:
        L = build_lock(args, dev)
        print(json.dumps(dict(router=ROUTER, pool=L["pool_size"], port_check=L["port_check"],
                              cells={k: v for k, v in L["cells"].items()}), indent=1, default=float))
        print("DRY RUN OK (lock built; test set not opened; nothing written)")
        return

    import tensorrt as trt
    import pynvml
    from hpc.a40_engines import match_device

    require(os.environ.get("SLURM_JOB_ID"), "Run on a Slurm allocation")
    require(torch.cuda.is_available() and dev.type == "cuda", "The held-out run needs the A40")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    gpu = torch.cuda.get_device_name(0)
    require("A40" in gpu, f"Expected an A40, got {gpu}")
    out = args.output
    require(not out.exists(), f"{out} exists; the held-out run is done once")
    t_start = time.time()

    engines_json = json.loads((args.stage_a / "engines.json").read_text())
    costs_json = json.loads((args.stage_a / "costs_pipeline.json").read_text())
    require(costs_json["meta"]["test_evaluated"] is False, "Stage A cost file is not test-free")

    # ---- lock BEFORE the test set is read
    L = build_lock(args, dev)
    names = L["names"]
    require([m["model"] for m in engines_json["engines"]] == names, "Stage A engine order differs from its predictions")
    ref = names.index(REFERENCE)
    costs = stage_a_costs(costs_json, names)
    out.mkdir(parents=True)
    np.savez(out / "deploy_logistic.npz", **L["params"])
    files = {str(Path(m["engine"])): m["engine_sha256"] for m in engines_json["engines"]}
    for p, d in files.items():
        require(sha256(p) == d, f"Stage A engine changed: {p}")
    for p in (args.policy, args.policy_coherent, args.scores):
        files[str(p)] = sha256(p)
    files[str(out / "deploy_logistic.npz")] = sha256(out / "deploy_logistic.npz")
    lock = dict(phase="locked before the test set was read", test_evaluated=False, router=ROUTER,
                rule="argmax_j mean P(j right) - lam * cost_j(B)/cost_ResNet101(B); FALLBACK = fixed ResNet101",
                cells=L["cells"], deploy="L2 logistic per classifier on 46 GPU compact features, fitted on the "
                f"5k router pool ({L['pool_size']} images)", port_check=L["port_check"], files=files,
                code_sha256=sha256(Path(__file__)), job=os.environ.get("SLURM_JOB_ID"),
                time_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
    (out / "lock.json").write_text(json.dumps(lock, indent=1, default=float) + "\n")
    log(event="locked", lock=str(out / "lock.json"))

    # ---- device, NVML, engines
    pynvml.nvmlInit()
    props = torch.cuda.get_device_properties(0)
    devices = [(i, pynvml.nvmlDeviceGetUUID(h), pynvml.nvmlDeviceGetPciInfo(h).busId)
               for i in range(pynvml.nvmlDeviceGetCount()) for h in [pynvml.nvmlDeviceGetHandleByIndex(i)]]
    nvml_index, nvml_method = match_device(devices, getattr(props, "uuid", None))
    handle = pynvml.nvmlDeviceGetHandleByIndex(nvml_index)
    energy = lambda: pynvml.nvmlDeviceGetTotalEnergyConsumption(handle)
    logger = trt.Logger(trt.Logger.WARNING)
    stream = torch.cuda.Stream()
    ALLOC = getattr(trt, "ExecutionContextAllocationStrategy", None)
    if ALLOC is not None and not hasattr(ALLOC, "ON_PROFILE_CHANGE"):
        ALLOC = None

    class Engine:
        """Deserialized engine, one context per optimization profile (as hpc.a40_serving)."""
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

    clf = {m["model"]: Engine(Path(m["engine"]).read_bytes(), [tuple(x) for x in m["profiles"]], 100)
           for m in engines_json["engines"]}
    plan = make_plan()
    mu = torch.tensor(plan["normalization_mean"], device="cuda").view(1, 3, 1, 1)
    sd = torch.tensor(plan["normalization_std"], device="cuda").view(1, 3, 1, 1)
    x128_dev = torch.empty((MAX_BATCH, 3, SIZE, SIZE), dtype=torch.float32, device="cuda")

    def prep128(raw):
        b = raw.shape[0]
        y = F.interpolate(raw.permute(0, 3, 1, 2).float(), size=(SIZE, SIZE), mode="bilinear", align_corners=False)
        y = y.round_().clamp_(0, 255).div_(255)
        x = x128_dev[:b]
        torch.sub(y, mu, out=x)
        return x.div_(sd)

    def classify_all(images):
        preds = np.zeros((len(names), len(images)), np.int64)
        probs = np.zeros((len(images), len(names)))
        raw_dev = torch.empty((MAX_BATCH, 32, 32, 3), dtype=torch.uint8, device="cuda")
        with torch.inference_mode(), torch.cuda.stream(stream):
            for a in range(0, len(images), MAX_BATCH):
                h = torch.from_numpy(images[a:a + MAX_BATCH])
                raw = raw_dev[:len(h)]
                raw.copy_(h)
                x = prep128(raw)
                for j, nm in enumerate(names):
                    preds[j, a:a + len(h)] = clf[nm](x).argmax(1).cpu().numpy()
                probs[a:a + len(h)] = L["lg"](gf.compact_texture(raw, texture=False)[0]).cpu().numpy()
        stream.synchronize()
        return preds, probs

    # engine sanity on development images: must reproduce stage A's predictions
    sa = np.load(args.stage_a / "predictions.npz", allow_pickle=False)
    pos = {int(k): i for i, k in enumerate(sa["index"])}
    dev_preds, _ = classify_all(L["pool_images"])
    stage_rows = np.array([pos[int(k)] for k in L["pool_index"]])
    agree = (dev_preds == sa["pred_trt_fp16_gpu"][:, stage_rows]).mean(1)
    require(agree.min() >= 0.995, f"Engines disagree with stage A: {dict(zip(names, agree))}")
    log(event="stage_a_agreement", **dict(zip(names, agree.tolist())))

    # ---- the test set, read once
    images, labels = load_cifar_test(args.data)
    require(images.shape == (10000, 32, 32, 3), "Expected the official 10k CIFAR-100 test set")
    preds, probs = classify_all(images)
    correct = preds == labels[None]
    fixed_acc = {nm: 100 * float(c.mean()) for nm, c in zip(names, correct)}
    log(event="test_fixed_accuracy", **fixed_acc)

    # ---- accuracy over request streams
    from hpc.complementarity_analysis import make_batches
    rng = np.random.default_rng(args.seed)
    acc_rows, streams0, choices0 = [], {}, {}
    for sname, coh in STREAMS.items():
        for b in BATCHES:
            draws = [make_batches(labels, b, rng, coh) for _ in range(args.draws)]
            if any(d is None or not len(d) for d in draws):
                continue
            streams0[(sname, b)] = draws[0]
            for o in OBJECTIVES:
                cell = L["cells"][f"{sname}|{o}|{b}"]
                cb = costs[o][b]
                rows = []
                for bt in draws:
                    ch = (np.full(len(bt), ref) if cell["decision"] != "route"
                          else choose(probs[bt].mean(1), cell["lam"], cb, ref))
                    rows.append(evaluate(correct, bt, ch, ref, cost=cb))
                    if bt is draws[0]:
                        choices0[(sname, o, b)] = ch
                ci = lift_ci(correct, draws[0], choices0[(sname, o, b)], ref, rng, args.boot)
                rcost = L["router_cost_calibration"][o].get(b, 0.0) if cell["decision"] == "route" else 0.0
                mean = lambda k: float(np.mean([r[k] for r in rows]))
                acc_rows.append(dict(stream=sname, objective=o, batch=b, decision=cell["decision"], lam=cell["lam"],
                                     accuracy=mean("accuracy"), ref_accuracy=mean("ref_accuracy"),
                                     random_accuracy=mean("random_accuracy"), gap_pp=mean("gap_pp"),
                                     lift_pp=mean("lift_pp"), lift_ci_draw0=ci,
                                     accounted_saving_pct=mean("accounted_saving_pct") - 100 * rcost / cb[ref],
                                     shares={names[j]: s for j, s in enumerate(np.mean([r["shares"] for r in rows], 0)) if s > 0},
                                     calibration_accuracy=cell.get("calibration_accuracy"),
                                     calibration_saving_pct=cell.get("calibration_saving_pct")))
                log(event="accuracy", **{k: v for k, v in acc_rows[-1].items() if k != "shares"})

    # ---- measured A40 serving on stream draw 0
    host_imgs = torch.from_numpy(images).pin_memory()
    ids_host = torch.empty(MAX_BATCH, dtype=torch.int64, pin_memory=True)
    choice_host = torch.empty(1, dtype=torch.int64, pin_memory=True)
    static = {b: torch.empty((b, 32, 32, 3), dtype=torch.uint8, device="cuda") for b in BATCHES}
    graphs, graph_out = {}, {}
    with torch.inference_mode():
        for b in BATCHES:
            fn = lambda xb: L["lg"](gf.compact_texture(xb, texture=False)[0]).mean(0)
            static[b].copy_(host_imgs[:b])
            side = torch.cuda.Stream()
            side.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(side):
                for _ in range(3):
                    fn(static[b])
            torch.cuda.current_stream().wait_stream(side)
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                graph_out[b] = fn(static[b])
            g.replay()
            torch.cuda.synchronize()
            eager = fn(static[b])
            diff = float((graph_out[b] - eager).abs().max())
            require(diff < 1e-5, f"Router graph differs from eager at B={b}: {diff}")
            graphs[b] = g
    lamnorm = {}
    for k, cell in L["cells"].items():
        sname, o, b = k.split("|")
        if cell["decision"] == "route":
            cb = costs[o][int(b)]
            lamnorm[k] = torch.as_tensor(cell["lam"] * cb / cb[ref], dtype=torch.float32, device="cuda")

    def window(step, nreq, b):
        """Run requests 0..nreq-1 (cycling) until >= min_seconds; median latency, energy per image."""
        times, i = [], 0
        t_end = time.perf_counter() + args.warmup_seconds
        while time.perf_counter() < t_end or i < 5:
            step(i % nreq)
            i += 1
        e0, start = energy(), time.perf_counter()
        while len(times) < nreq or time.perf_counter() - start < args.min_seconds:
            t0 = time.perf_counter()
            step(len(times) % nreq)
            times.append(time.perf_counter() - t0)
        e1 = energy()
        return dict(latency_ms=1000 * float(np.median(times)), ms_per_image=1000 * float(np.sum(times)) / (len(times) * b),
                    energy_mj_per_image=(e1 - e0) / (len(times) * b), requests=len(times))

    serve_rows, served_check = [], {}
    torch.cuda.synchronize()
    time.sleep(2)
    e0, t0 = energy(), time.perf_counter()
    time.sleep(args.idle_seconds)
    idle_w = (energy() - e0) / 1000 / max(time.perf_counter() - t0, 1e-9)
    with torch.inference_mode(), torch.cuda.stream(stream):
        for (sname, b), bt in streams0.items():
            order = torch.from_numpy(np.ascontiguousarray(bt.reshape(-1)))
            host = host_imgs[order].pin_memory()                  # requests in stream order
            nreq = len(bt)
            raw = static[b]
            served = {}

            def run_clf(j, i, record=None):
                lg = clf[names[j]](prep128(raw))
                ids_host[:b].copy_(lg.argmax(1), non_blocking=True)
                stream.synchronize()
                if record is not None:
                    record[i] = ids_host[:b].numpy().copy()

            def fixed(i, record=None):
                raw.copy_(host[i * b:(i + 1) * b], non_blocking=True)
                run_clf(ref, i, record)

            def make_router(key, record=None):
                ln = lamnorm[key]

                def step(i):
                    raw.copy_(host[i * b:(i + 1) * b], non_blocking=True)
                    graphs[b].replay()
                    choice_host.copy_((graph_out[b] - ln).argmax().view(1), non_blocking=True)
                    stream.synchronize()
                    run_clf(int(choice_host[0]), i, record)
                return step

            def make_random(ch):
                perm = np.random.default_rng(args.seed + b).permutation(ch)

                def step(i):
                    raw.copy_(host[i * b:(i + 1) * b], non_blocking=True)
                    run_clf(int(perm[i]), i)
                return step

            def make_router_only(key):
                ln = lamnorm[key]

                def step(i):
                    raw.copy_(host[i * b:(i + 1) * b], non_blocking=True)
                    graphs[b].replay()
                    choice_host.copy_((graph_out[b] - ln).argmax().view(1), non_blocking=True)
                    stream.synchronize()
                return step

            arms = {"fixed-resnet101": fixed}
            for o in OBJECTIVES:
                key = f"{sname}|{o}|{b}"
                if key in lamnorm:
                    arms[f"router-{o}"] = make_router(key)
                    arms[f"random-same-share-{o}"] = make_random(choices0[(sname, o, b)])
                    arms[f"router-only-{o}"] = make_router_only(key)
            # served predictions = offline predictions (one pass, before timing)
            rec = {}
            for i in range(nreq):
                fixed(i, rec)
            served_check[f"{sname}|{b}|fixed"] = float(np.mean([(rec[i] == preds[ref][bt[i]]).mean() for i in range(nreq)]))
            for o in OBJECTIVES:
                key = f"{sname}|{o}|{b}"
                if key in lamnorm:
                    rec = {}
                    step = make_router(key, rec)
                    for i in range(nreq):
                        step(i)
                    ch = choices0[(sname, o, b)]
                    served_check[f"{key}|router"] = float(np.mean([(rec[i] == preds[ch[i]][bt[i]]).mean() for i in range(nreq)]))
                    served[o] = 100 * float(np.mean([(rec[i] == labels[bt[i]]).mean() for i in range(nreq)]))
            res = {name: [] for name in arms}
            order_rng = np.random.default_rng(b)
            for rep in range(args.repeats):
                for name in order_rng.permutation(list(arms)):
                    res[name].append(window(arms[name], nreq, b))
            for name, rows in res.items():
                med = {k: float(np.median([r[k] for r in rows])) for k in ("latency_ms", "ms_per_image", "energy_mj_per_image")}
                serve_rows.append(dict(stream=sname, batch=b, arm=name, **med))
                log(event="serve", **serve_rows[-1])
            for o, acc in served.items():
                log(event="served_accuracy", stream=sname, batch=b, objective=o, accuracy=acc)
    worst = min(served_check.values()) if served_check else 1.0
    log(event="served_vs_offline_agreement", worst=worst)

    # ---- results
    def arm(sname, b, name):
        return next((r for r in serve_rows if r["stream"] == sname and r["batch"] == b and r["arm"] == name), None)

    table = []
    for r in acc_rows:
        f = arm(r["stream"], r["batch"], "fixed-resnet101")
        ro = arm(r["stream"], r["batch"], f"router-{r['objective']}")
        rr = arm(r["stream"], r["batch"], f"random-same-share-{r['objective']}")
        sav = lambda x, k: None if x is None or f is None else 100 * (1 - x[k] / f[k])
        table.append(dict(r, measured_latency_saving_pct=sav(ro, "latency_ms") if ro else 0.0,
                          measured_ms_per_image_saving_pct=sav(ro, "ms_per_image") if ro else 0.0,
                          measured_energy_saving_pct=sav(ro, "energy_mj_per_image") if ro else 0.0,
                          random_latency_saving_pct=sav(rr, "latency_ms"), random_energy_saving_pct=sav(rr, "energy_mj_per_image")))
    result = dict(stage="HELD-OUT: official CIFAR-100 test set (10k), router and rule locked before the test was read",
                  router=ROUTER, gpu=gpu, nvml=nvml_method, idle_w=idle_w, job=os.environ.get("SLURM_JOB_ID"),
                  fixed_accuracy=fixed_acc, stage_a_agreement=dict(zip(names, agree.tolist())),
                  served_vs_offline_agreement=served_check, rows=table, serving=serve_rows,
                  draws=args.draws, repeats=args.repeats, seconds=round(time.time() - t_start, 1))
    (out / "heldout.json").write_text(json.dumps(result, indent=1, default=float) + "\n")
    pct = lambda v: "-" if v is None else f"{v:+.1f}%"
    Lmd = ["# Held-out test: compact-logistic feature router on the A40", "",
           f"HELD-OUT: official CIFAR-100 test set (10k), read once. Router, lam and ROUTE/FALLBACK locked on the 5k "
           f"router pool before the test was read (lock.json). GPU {gpu}, idle {idle_w:.1f} W. Accuracy: stage A TensorRT "
           f"FP16 engines, mean over {args.draws} request streams; lift = accuracy over the same-share random mix "
           "(95% CI on stream 0). Savings vs fixed ResNet101 on the same stream, measured end to end on the A40 "
           "(router cost included); 'random' = the router's choices permuted, no router.", "",
           "Fixed accuracy on test: " + ", ".join(f"{n} {a:.2f}" for n, a in sorted(fixed_acc.items(), key=lambda kv: -kv[1])), ""]
    for sname in STREAMS:
        Lmd += [f"## {sname} stream", "",
                "| B | objective | decision | accuracy | vs RN101 pp | lift pp [CI] | latency saving | energy saving | "
                "random: latency / energy | calibration: accuracy / saving | shares |", "|---|---|---|---|---|---|---|---|---|---|---|"]
        for r in [t for t in table if t["stream"] == sname]:
            sh = ", ".join(f"{k} {100 * v:.0f}%" for k, v in sorted(r["shares"].items(), key=lambda kv: -kv[1]))
            cal = "-" if r["calibration_accuracy"] is None else f"{r['calibration_accuracy']:.2f} / {r['calibration_saving_pct']:.1f}%"
            Lmd.append(f"| {r['batch']} | {r['objective']} | {r['decision'].upper()} | {r['accuracy']:.2f} | {r['gap_pp']:+.2f} | "
                       f"{r['lift_pp']:+.2f} [{r['lift_ci_draw0'][0]:+.2f}, {r['lift_ci_draw0'][1]:+.2f}] | "
                       f"{pct(r['measured_latency_saving_pct'])} | {pct(r['measured_energy_saving_pct'])} | "
                       f"{pct(r['random_latency_saving_pct'])} / {pct(r['random_energy_saving_pct'])} | {cal} | {sh} |")
        Lmd.append("")
    Lmd += [f"Engines vs stage A on 512 pool images: min agreement {agree.min():.4f}. Served vs offline predictions: "
            f"min agreement {worst:.4f}.", ""]
    (out / "heldout.md").write_text("\n".join(Lmd))
    print("\n".join(Lmd))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--base", type=Path, required=True)
    p.add_argument("--evidence", type=Path, required=True)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--stage-a", type=Path, required=True)
    p.add_argument("--policy", type=Path, required=True, help="policy_pool5k/policy.json (shuffled lock)")
    p.add_argument("--policy-coherent", type=Path, required=True, help="policy_pool5k_coherent4/policy.json")
    p.add_argument("--scores", type=Path, required=True, help=f"fast_feature_routers_v1/scores/{ROUTER}.npz")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--device", default="cuda")
    p.add_argument("--draws", type=int, default=30)
    p.add_argument("--boot", type=int, default=1000)
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--min-seconds", type=float, default=2.0)
    p.add_argument("--warmup-seconds", type=float, default=0.3)
    p.add_argument("--idle-seconds", type=float, default=10.0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--dry-run", action="store_true", help="build the lock on any device; the test set is not opened")
    run(p.parse_args(argv))


if __name__ == "__main__":
    main()
