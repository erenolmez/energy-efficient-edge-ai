"""Evolved batch router on the A40 (PERTINENCE-style): one FC layer on batch-pooled ResNet8x2 features,
trained by evolution on the real batch objective, locked on calibration, then one held-out run.

Why: the head-batch router (job 5) trains P(correct) per image with BCE and then a fixed rule sums it
over the request; at B >= 8 the per-image signal averages away and it collapses to ResNet101. Here the
batch decision itself is optimized: fitness = measured A40 cost of the chosen classifier at that batch
size + a hard penalty per pp of accuracy below ResNet101 beyond an allowance (hpc/evo_search.py). The
argmax decision is not differentiable, hence CMA-ES and a GA over the FC weights.

Policy: router features F (B x 128, ResNet8x2 trained on the 40k classifier_train images, frozen; job 5
checkpoint) -> PCA to k dims (fit on development images) -> pooled over the request (mean, or mean and
std) -> standardized -> W s + b -> argmax = the one classifier that serves the whole request. PCA and
standardization are fixed linear maps, so it is one FC layer on the pooled features.

Roles (as job 5): development = classifier_validation 5k + router_train 3k (evolution fitness);
calibration = router_calibration 2k (lock: per batch size, objective and search algorithm, the cheapest
candidate within 1 pp of ResNet101 on the same calibration requests, fixed classifiers competing, so a
fallback is explicit and reported as such); held-out = official CIFAR-100 test 10k, once, with the lock
(a follow-up comparison: this test set has been seen before).

PERTINENCE-faithful variant (family pertinence-ga): a GA over loss genes (cost weight, accuracy-shortfall
penalty, allowance, temperature, L2, batch weighting scheme) as in PERTINENCE Fig. 5; each individual trains
the same FC head by gradient descent on classifier_validation requests; fitness = (measured relative A40
cost, accuracy gap vs ResNet101) on router_train requests; the Pareto front goes to the calibration lock.

Costs: measured on this A40 in the calibration job (never the RTX 2060 numbers): per batch size, fixed
classifier j end to end, and "router + classifier j" end to end (router engine, pooled decision, host
sync, then classifier j). Evolution and the lock use these. All eight bank engines stay resident (stage
A engines, loads/evictions = 0); the router is a TensorRT FP16 feature engine built here.

  --phase calibrate   build the feature engine, A40 cost table, features, evolution, lock (no test images)
  --phase heldout     test 10k once with the lock: accuracy, end-to-end latency and energy, model shares
"""
from __future__ import annotations

import argparse
import inspect
import json
import os
from pathlib import Path
import sys
import time

import numpy as np

from hpc.a40_serving import make_stream, require, sha256, summarize_times, write, log
from hpc.a40_cascades import (boot_ci, BATCHES, OBJECTIVES, REFERENCE, MAX_BATCH, SIZE, STATIC,
                              BUDGET_PP, DEV_ROLES, CAL_ROLE, SHORT)
from hpc import evo_search as ES

ALGOS = ("cmaes", "ga")
STATS = ("mean", "meanstd")
ALLOWANCES = (0.0, 0.25, 0.5, 0.75, 1.0)
FAMILIES = tuple(f"evo-{a}" for a in ALGOS) + ("pertinence-ga",)
TWO_MODEL = "evo-cmaes-2m"              # CMA-ES restricted to ResNet101 + MobileNetV3-L (the two models the routers use)
ALL_FAMILIES = FAMILIES + (TWO_MODEL,)
LOCK_RULES = ("point", "ci")            # point: calibration gap >= -1 pp (v1); ci: 95% lower bound of the gap >= -1 pp
MASKED = -1.0e4                         # bias of a classifier outside a restricted bank (never chosen)


def gap_ci_images(correct, bt, ch, ref, rng, n_boot=1000):
    """Calibration gap vs ResNet101 in pp with a 95% bootstrap interval over IMAGES (the independent unit; the
    repeated calibration draws reuse the same 2k images). Each image's difference is averaged over its draws."""
    d = correct[np.asarray(ch)[:, None], bt].astype(float) - correct[ref][bt]
    idx = bt.ravel()
    tot = np.bincount(idx, d.ravel(), minlength=correct.shape[1])
    cnt = np.bincount(idx, minlength=correct.shape[1])
    v = tot[cnt > 0] / cnt[cnt > 0]
    boots = np.array([v[rng.integers(0, len(v), len(v))].mean() for _ in range(n_boot)])
    return 100 * float(v.mean()), 100 * float(np.percentile(boots, 2.5)), 100 * float(np.percentile(boots, 97.5))


def lock_pick(rows, rule, obj):
    """Cheapest candidate whose calibration gap (rule point) or its 95% lower bound (rule ci) is >= -1 pp."""
    key = "gap_pp" if rule == "point" else "gap_lo_pp"
    ok = [r for r in rows if r[key] >= -BUDGET_PP - 1e-9]
    return min(ok, key=lambda r: (r["cost"][obj], -r["gap_pp"])) if ok else None
ROUTER_CKPT = "resnet8w2-s42.pt"
COMPARE_FAMILIES = ("head-batch", "class-batch")


def short(nm):
    return SHORT.get(nm, nm)


def run(args):
    import torch
    import torch.nn.functional as F
    from torchvision.datasets import CIFAR100
    import tensorrt as trt
    import pynvml

    from hpc.a40_engines import match_device
    from hpc.a40_routers2 import router_net
    from hpc.clean_protocol import validate_split
    from hpc.router_suite import measure_serial
    from hpc.scratch_recipes import make_plan

    heldout = args.phase == "heldout"
    require(os.environ.get("SLURM_JOB_ID"), "Run on a Slurm allocation, not a login node")
    require(torch.cuda.is_available(), "Needs the A40")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    gpu = torch.cuda.get_device_name(0)
    require("A40" in gpu or args.allow_other_gpu, f"Expected an A40, got {gpu}")
    out = args.output / args.phase
    require(not out.exists(), f"{out} exists; each phase runs once")
    code_sha = {p.name: sha256(p) for p in (Path(__file__), Path(ES.__file__))}
    engines_json = json.loads((args.stage_a / "engines.json").read_text())
    names = [m["model"] for m in engines_json["engines"]]
    require(len(names) == 8 and REFERENCE in names, "Stage A must hold all eight engines")
    require(engines_json["device"]["name"] == gpu, "GPU model differs from stage A")
    ref = names.index(REFERENCE)
    r_ck = args.routers2 / "router" / ROUTER_CKPT
    require(r_ck.exists(), f"Router checkpoint missing: {r_ck} (job 5 train phase)")
    lock = None
    if heldout:
        lock = json.loads((args.output / "calibrate" / "lock.json").read_text())
        require(lock.get("phase") == "calibration" and lock.get("test_evaluated") is False, "Not a calibration lock")
        for path, digest in lock["files"].items():
            require(sha256(path) == digest, f"Locked file changed: {path}")
        require(lock["code_sha256"] == code_sha, "Evo router code changed since the lock")
    out.mkdir(parents=True)
    (out / "engines").mkdir()

    # ---- data (calibrate: development + calibration of the train split; heldout: official test 10k)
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
        img_index = np.concatenate(parts)
        role = np.concatenate([np.full(len(p), 0 if i < len(DEV_ROLES) else 1) for i, p in enumerate(parts)])
        images = np.ascontiguousarray(ds.data[img_index]); labels = np.asarray(ds.targets, int)[img_index]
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

    class Engine:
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

    files = {}
    E = []
    for nm in names:
        m = next(e for e in engines_json["engines"] if e["model"] == nm)
        p = Path(m["engine"])
        require(sha256(p) == m["engine_sha256"], f"Stage A engine changed: {p}")
        files[str(p)] = m["engine_sha256"]
        E.append(Engine(p.read_bytes(), [tuple(x) for x in m["profiles"]]))
    free_after_bank, total_mem = torch.cuda.mem_get_info()
    log(event="bank_resident", models=len(E), free_gib=free_after_bank / 2 ** 30, total_gib=total_mem / 2 ** 30)

    mu_n = torch.tensor(plan["normalization_mean"], device="cuda").view(1, 3, 1, 1)
    sd_n = torch.tensor(plan["normalization_std"], device="cuda").view(1, 3, 1, 1)
    raw_dev = torch.empty((MAX_BATCH, 32, 32, 3), dtype=torch.uint8, device="cuda")
    x128_dev = torch.empty((MAX_BATCH, 3, SIZE, SIZE), dtype=torch.float32, device="cuda")
    x32_dev = torch.empty((MAX_BATCH, 3, 32, 32), dtype=torch.float32, device="cuda")

    def prep128(raw):
        b = raw.shape[0]
        y = F.interpolate(raw.permute(0, 3, 1, 2).float(), size=(SIZE, SIZE), mode="bilinear", align_corners=False)
        y = y.round_().clamp_(0, 255).div_(255)
        x = x128_dev[:b]
        torch.sub(y, mu_n, out=x)
        return x.div_(sd_n)

    def prep32(raw):
        b = raw.shape[0]
        x = x32_dev[:b]
        torch.sub(raw.permute(0, 3, 1, 2).float().div_(255), mu_n, out=x)
        return x.div_(sd_n)

    # ---- router feature engine (frozen ResNet8x2 -> pooled 128-d features), TensorRT FP16
    ck = torch.load(r_ck, map_location="cpu", weights_only=False)
    net = router_net().cuda().eval()
    net.load_state_dict(ck["state"], strict=True)
    files[str(r_ck)] = sha256(r_ck)

    class Feat(torch.nn.Module):
        def __init__(self, net):
            super().__init__(); self.net = net

        def forward(self, x):
            return self.net.features(x)

    feat_torch = Feat(net).eval()
    profiles = [(b, b, b) for b in STATIC] + [(1, 32, MAX_BATCH)]
    if heldout:
        eng_path = Path(lock["router_engine"])
    else:
        onnx_path, eng_path = out / "engines" / "router_feat.onnx", out / "engines" / "router_feat_fp16.engine"
        kw = dict(input_names=["input"], output_names=["feat"], opset_version=17,
                  dynamic_axes={"input": {0: "batch"}, "feat": {0: "batch"}})
        if "dynamo" in inspect.signature(torch.onnx.export).parameters:
            kw["dynamo"] = False
        with torch.no_grad():
            torch.onnx.export(feat_torch, torch.zeros(1, 3, 32, 32, device="cuda"), str(onnx_path), **kw)
        builder = trt.Builder(logger)
        network = builder.create_network(0)
        parser = trt.OnnxParser(network, logger)
        require(parser.parse(onnx_path.read_bytes()), "Router ONNX parse failed")
        config = builder.create_builder_config()
        config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 256 * 1024 ** 2)
        config.set_flag(trt.BuilderFlag.FP16)
        for lo, opt, hi in profiles:
            prof = builder.create_optimization_profile()
            prof.set_shape("input", (lo, 3, 32, 32), (opt, 3, 32, 32), (hi, 3, 32, 32))
            config.add_optimization_profile(prof)
        blob = builder.build_serialized_network(network, config)
        require(blob is not None, "Router engine build failed")
        eng_path.write_bytes(bytes(blob))
        del builder, network, parser, config, blob
    RF = Engine(eng_path.read_bytes(), profiles, out_cols=net.dim)
    files[str(eng_path)] = sha256(eng_path)

    # ---- one pass: router features from the engine (+ parity vs PyTorch FP32) and, where needed, bank predictions
    host_all = torch.from_numpy(images).pin_memory()
    feats = np.zeros((n, net.dim), np.float32)
    preds = np.zeros((8, n), np.int64)
    cos, dmax = [], 0.0
    with torch.inference_mode(), torch.cuda.stream(stream):
        for a in range(0, n, MAX_BATCH):
            h = host_all[a:a + MAX_BATCH]
            raw = raw_dev[:len(h)]
            raw.copy_(h, non_blocking=True)
            x32 = prep32(raw)
            fe = RF(x32).float()
            ft = feat_torch(x32).float()
            feats[a:a + len(h)] = fe.cpu().numpy()
            cos.append(F.cosine_similarity(fe, ft, dim=1).min().item())
            dmax = max(dmax, float((fe - ft).abs().max() / ft.abs().max().clamp_min(1e-6)))
            x = prep128(raw)                  # bank predictions (calibration re-checks them against stage A)
            for j in range(8):
                preds[j, a:a + len(h)] = E[j](x).argmax(1).cpu().numpy()
        stream.synchronize()
    parity = dict(min_cosine=float(np.min(cos)), max_rel_abs_diff=dmax)
    require(parity["min_cosine"] >= 0.995, f"Router feature engine parity failed: {parity}")
    correct = preds == labels[None]
    if not heldout:
        sa = np.load(args.stage_a / "predictions.npz", allow_pickle=False)
        require([str(x) for x in sa["models"]] == names, "Stage A prediction order differs")
        pos = {int(k): i for i, k in enumerate(sa["index"])}
        rows = np.array([pos[int(k)] for k in img_index])
        agree = (preds == sa["pred_trt_fp16_gpu"][:, rows]).mean(1)
        require(agree.min() >= 0.995, f"Engine predictions differ from stage A: {dict(zip(names, agree))}")
        log(event="stage_a_agreement", **{short(nm): float(a_) for nm, a_ in zip(names, agree)})
    log(event="pass", parity=parity, fixed_accuracy={short(nm): 100 * float(c.mean()) for nm, c in zip(names, correct)})

    # ---- serving path (GPU) for an evolved policy
    ids_h = torch.empty(MAX_BATCH, dtype=torch.int64, pin_memory=True)
    ch_h = torch.empty(1, dtype=torch.int64, pin_memory=True)

    class GPUPolicy:
        def __init__(self, pol):
            t = lambda v: torch.tensor(np.asarray(v, np.float32), device="cuda")
            self.pm, self.P, self.mu, self.sd = t(pol["pca_mean"]), t(pol["pca"]), t(pol["mu"]), t(pol["sd"])
            self.W, self.b, self.std = t(pol["W"]), t(pol["b"]), pol["stat"] == "meanstd"

        def decide(self, f):
            z = (f - self.pm) @ self.P.T
            s = torch.cat([z.mean(0), z.std(0, unbiased=False)]) if self.std else z.mean(0)
            return (self.W @ ((s - self.mu) / self.sd) + self.b).argmax()

    def serve_fixed(j, raw, b):
        x = prep128(raw)
        ids_h[:b].copy_(E[j](x).argmax(1), non_blocking=True)
        stream.synchronize()
        return ids_h[:b].numpy().copy()

    def serve_evo(gp, raw, b, force=None):
        f = RF(prep32(raw)).float()
        ch_h.copy_(gp.decide(f).view(1), non_blocking=True)
        x = prep128(raw)                       # enqueued while the host waits for the decision
        stream.synchronize()
        j = int(ch_h[0]) if force is None else force
        ids_h[:b].copy_(E[j](x).argmax(1), non_blocking=True)
        stream.synchronize()
        return ids_h[:b].numpy().copy()

    def router_only(gp, raw):
        f = RF(prep32(raw)).float()
        ch_h.copy_(gp.decide(f).view(1), non_blocking=True)
        stream.synchronize()
        return None

    # ---- the A40 cost table (calibration) or the locked one
    def window(step, seconds, warm):
        with torch.inference_mode(), torch.cuda.stream(stream):
            t, e, _ = measure_serial(lambda i: (step(), None)[1], 1, 1, energy, seconds, warm)
        return [1000 * float(np.median(t)), e / len(t)]

    k = args.pca_k
    if heldout:
        table = lock["cost_table"]
    else:
        dummy = dict(pca_mean=np.zeros(net.dim), pca=np.eye(k, net.dim), mu=np.zeros(2 * k), sd=np.ones(2 * k),
                     W=np.random.default_rng(0).standard_normal((8, 2 * k)), b=np.zeros(8), stat="meanstd")
        gdummy = GPUPolicy(dummy)
        table = dict(fixed={}, evo={}, router={}, note="per request: [median ms, mean mJ]; evo[j] = router + decision + classifier j")
        for b in BATCHES:
            def load(b=b):
                raw = raw_dev[:b]; raw.copy_(host_all[:b], non_blocking=True); return raw
            for j in range(8):
                table["fixed"].setdefault(str(j), {})[str(b)] = window(lambda j=j: serve_fixed(j, load(), b), args.cost_seconds, 0.2)
                table["evo"].setdefault(str(j), {})[str(b)] = window(lambda j=j: serve_evo(gdummy, load(), b, force=j), args.cost_seconds, 0.2)
            table["router"][str(b)] = window(lambda: router_only(gdummy, load()), args.cost_seconds, 0.2)
            log(event="cost", batch=b, fixed_ms={short(nm): table["fixed"][str(j)][str(b)][0] for j, nm in enumerate(names)},
                evo_ms={short(nm): table["evo"][str(j)][str(b)][0] for j, nm in enumerate(names)},
                router_ms=table["router"][str(b)][0])
    oi = lambda o: 0 if o == "latency" else 1
    fixed_cost = lambda j, b, o: table["fixed"][str(j)][str(b)][oi(o)]
    evo_cost = lambda j, b, o: table["evo"][str(j)][str(b)][oi(o)]

    # ---- evolution (development) and lock (calibration)
    if not heldout:
        cal_idx = np.flatnonzero(role == 1)
        locked, cal_info, P, pca_mean = search_and_lock(feats, correct, role, (len(parts[0]), len(parts[1])), table, names, ref, k, args,
                                                        device="cuda")
        result = dict(label="CALIBRATION: evolution on development (classifier_validation + router_train), lock on "
                            "router_calibration 2k; test not opened", phase="calibrate", test_evaluated=False, gpu=gpu,
                      job=os.environ.get("SLURM_JOB_ID"), code_sha256=code_sha, models=names, parity=parity,
                      fixed_accuracy={nm: 100 * float(correct[j, cal_idx].mean()) for j, nm in enumerate(names)},
                      cost_table=table, locked=locked, calibration=cal_info,
                      vram=dict(free_gib_after_bank=free_after_bank / 2 ** 30, total_gib=total_mem / 2 ** 30, loads_evictions=0))
        write(out / "evo_calibrate.json", result)
        (out / "evo_calibrate.md").write_text(markdown_cal(result) + "\n")
        write(out / "lock.json", dict(phase="calibration", test_evaluated=False, code_sha256=code_sha, locked=locked,
                                      cost_table=table, router_engine=str(eng_path), router_checkpoint=str(r_ck),
                                      files=files, models=names, pca_k=k, job=os.environ.get("SLURM_JOB_ID")))
        print(markdown_cal(result), flush=True)
        return

    # ---- held-out: offline accuracy on the timed stream, then measured serving
    locked = lock["locked"]
    srng, brng = np.random.default_rng(args.seed + 1), np.random.default_rng(args.seed + 3)
    eval_idx = np.arange(n)
    timing, offline = [], []
    for b in BATCHES:
        bt = eval_idx[make_stream(n, b, srng)[0]]
        nb = len(bt)
        host = torch.from_numpy(np.ascontiguousarray(images[bt.reshape(-1)])).pin_memory()
        refc = correct[ref][bt].astype(float)
        arms = {"fixed-resnet101": ("fixed", ref)}
        keys_of = {}
        for key, L in locked.items():
            if L["batch"] != b:
                continue
            if L["fallback"]:
                nm = f"fixed-{names[L['policy']['model']]}"
                arms.setdefault(nm, ("fixed", L["policy"]["model"]))
            else:
                nm = f"{L['family']}: {L['objective']} lock ({L['policy']['name']})"
                arms.setdefault(nm, ("evo", L["policy"]))
            keys_of.setdefault(nm, []).append(key)
        plans = {}
        for nm, (kind, pol) in arms.items():
            ch = np.full(nb, pol) if kind == "fixed" else ES.policy_choice(pol, feats, bt)
            got = correct[ch[:, None], bt]
            plans[nm] = (kind, pol, ch)
            sh = np.bincount(ch, minlength=8) / nb
            cost_pred = {o: float(np.mean([fixed_cost(j, b, o) if kind == "fixed" else evo_cost(j, b, o) for j in ch]))
                         for o in OBJECTIVES}
            offline.append(dict(batch=b, arm=nm, locks=keys_of.get(nm, []), accuracy=100 * float(got.mean()),
                                gap_pp=100 * float(got.mean() - refc.mean()),
                                gap_ci=[100 * v for v in boot_ci(got.astype(float) - refc, brng, args.boot)],
                                shares=sh.tolist(),
                                predicted_saving_pct={o: 100 * (1 - cost_pred[o] / fixed_cost(ref, b, o)) for o in OBJECTIVES}))
            log(event="offline", **{kk: v for kk, v in offline[-1].items() if kk != "shares"},
                shares={short(x): round(float(s_), 3) for x, s_ in zip(names, sh) if s_ >= 0.005})

        def load(i):
            raw = raw_dev[:b]; raw.copy_(host[i * b:(i + 1) * b], non_blocking=True); return raw

        gpols = {nm: GPUPolicy(p[1]) for nm, p in plans.items() if p[0] == "evo"}
        plan_arms = list(plans) + (["router-only"] if gpols else [])
        any_gp = next(iter(gpols.values()), None)
        for rep in range(args.repeats):
            order = list(range(len(plan_arms)))
            np.random.default_rng([args.seed, b, rep]).shuffle(order)
            for o_ in order:
                nm = plan_arms[o_]
                if nm == "router-only":
                    step = lambda i: router_only(any_gp, load(i))
                elif plans[nm][0] == "fixed":
                    step = lambda i, j=plans[nm][1]: serve_fixed(j, load(i), b)
                else:
                    step = lambda i, gp=gpols[nm]: serve_evo(gp, load(i), b)
                with torch.inference_mode(), torch.cuda.stream(stream):
                    times, e, served = measure_serial(step, nb, b, energy, args.min_seconds, args.warmup_seconds)
                row = summarize_times(times, e, b * len(times))
                row.update(batch=b, arm=nm, repeat=rep)
                if nm != "router-only":
                    ch = plans[nm][2]
                    row["served_accuracy"] = 100 * float((served == labels[bt]).mean())
                    row["served_vs_offline_mismatch"] = int((served != preds[ch[:, None], bt]).sum())
                timing.append(row); log(event="timing", **row)
        write(out / "partial.json", dict(timing=timing, offline=offline))

    agg = []
    for b in BATCHES:
        rows_b = {}
        for t in timing:
            if t["batch"] == b:
                rows_b.setdefault(t["arm"], []).append(t)
        made = []
        for a, rs in rows_b.items():
            med = {kk: float(np.median([r[kk] for r in rs if r.get(kk) is not None]))
                   for kk in ("latency_ms", "latency_p90_ms", "ms_per_image", "energy_mj_per_image", "served_accuracy")
                   if any(r.get(kk) is not None for r in rs)}
            made.append(dict(batch=b, arm=a, repeats=len(rs), **med, mismatch=max(r.get("served_vs_offline_mismatch", 0) for r in rs)))
        refrow = next(r for r in made if r["arm"] == "fixed-resnet101")
        for row in made:
            row["latency_saving_pct"] = 100 * (1 - row["ms_per_image"] / refrow["ms_per_image"])
            if row.get("energy_mj_per_image") and refrow.get("energy_mj_per_image"):
                row["energy_saving_pct"] = 100 * (1 - row["energy_mj_per_image"] / refrow["energy_mj_per_image"])
        agg += made
    free, total = torch.cuda.mem_get_info()
    compare = job5_comparison(args.routers2 / "heldout" / "routers2_heldout.json")
    result = dict(label="HELD-OUT (follow-up comparison: this test set has been seen before), official CIFAR-100 test 10k, "
                        "policies locked on router_calibration 2k", phase="heldout", test_evaluated=True, gpu=gpu,
                  job=os.environ.get("SLURM_JOB_ID"), code_sha256=code_sha, models=names, parity=parity,
                  fixed_accuracy={nm: 100 * float(correct[j].mean()) for j, nm in enumerate(names)},
                  locked=locked, offline=offline, timing=agg, timing_raw=timing, job5=compare,
                  vram=dict(free_gib=free / 2 ** 30, total_gib=total / 2 ** 30, loads_evictions=0))
    write(out / "evo_heldout.json", result)
    (out / "evo_heldout.md").write_text(markdown_heldout(result) + "\n")
    (out / "partial.json").unlink(missing_ok=True)
    print(markdown_heldout(result), flush=True)


def search_and_lock(feats, correct, role, part_sizes, table, names, ref, k, args, device=None):
    """Evolution (CMA-ES, GA, PERTINENCE-style GA) on development requests and the lock on calibration requests.
    Pure numpy apart from the optional torch fitness device; no test images."""
    oi = lambda o: 0 if o == "latency" else 1
    fixed_cost = lambda j, b, o: table["fixed"][str(j)][str(b)][oi(o)]
    evo_cost = lambda j, b, o: table["evo"][str(j)][str(b)][oi(o)]
    if device is not None:                                            # check the torch fitness path against numpy once
        try:
            r_ = np.random.default_rng(1)
            S_, A_ = r_.standard_normal((64, 5)), r_.random((64, 8))
            th_ = r_.standard_normal((6, 8 * 6))
            a_ = ES.Problem(S_, A_, np.linspace(0.1, 1, 8), ref, 0.5).evaluate(th_)
            b_ = ES.Problem(S_, A_, np.linspace(0.1, 1, 8), ref, 0.5, device=device).evaluate(th_)
            require(all(np.allclose(x, y, atol=1e-4) for x, y in zip(a_, b_)), "torch fitness differs from numpy")
        except Exception as exc:                                      # numpy is slower but exact
            log(event="fitness_device_fallback", error=repr(exc)); device = None
    if True:
        dev_idx, cal_idx = np.flatnonzero(role == 0), np.flatnonzero(role == 1)
        n_cv = part_sizes[0]                                          # classifier_validation first, then router_train
        head_idx, fit_idx = dev_idx[dev_idx < n_cv], dev_idx[dev_idx >= n_cv]
        require(len(head_idx) == part_sizes[0] and len(fit_idx) == part_sizes[1], "Development role split mismatch")
        pca_mean = feats[dev_idx].mean(0)
        ev, vec = np.linalg.eigh(np.cov((feats[dev_idx] - pca_mean).T))
        P = vec[:, ::-1][:, :k].T                                     # k x 128
        z = (feats - pca_mean) @ P.T
        log(event="pca", k=k, explained=float(ev[::-1][:k].sum() / ev.sum()))
        fams = tuple(args.families)
        mnl = names.index("mobilenetv3_large")
        runs = [a for a in ALGOS if f"evo-{a}" in fams] + (["cmaes-2m"] if TWO_MODEL in fams else [])
        rng = np.random.default_rng(args.seed)
        cands, search_log = {}, []
        t0 = time.time()
        for b in BATCHES:
            bt = dev_idx[ES.training_requests(len(dev_idx), b, rng)]
            A = ES.batch_accuracy(correct, bt)
            for stat in STATS:
                if b == 1 and stat == "meanstd":
                    continue                                          # std of one image is 0: same as mean
                Sr = ES.pool(z, bt, stat)
                mu_s, sd_s = Sr.mean(0), np.maximum(Sr.std(0), 1e-6)
                S = (Sr - mu_s) / sd_s
                for o in OBJECTIVES:
                    cost = np.array([evo_cost(j, b, o) for j in range(8)]) / fixed_cost(ref, b, o)
                    for allow in ALLOWANCES:
                        for algo in runs:
                            sub = [ref, mnl] if algo == "cmaes-2m" else list(range(8))
                            sref = sub.index(ref)
                            prob = ES.Problem(S, A[:, sub], cost[sub], sref, allow, device=device)
                            x0 = ES.init_genome(len(sub), S.shape[1], sref)
                            seed = int(rng.integers(1 << 31))
                            if algo in ("cmaes", "cmaes-2m"):
                                th, fbest, hist = ES.cmaes(lambda X: prob.evaluate(X)[0], x0, args.sigma, args.generations,
                                                           popsize=args.popsize, seed=seed)
                            else:
                                th, fbest, hist = ES.ga(lambda X: prob.evaluate(X)[0], x0, args.sigma, args.generations // 2,
                                                        popsize=2 * args.popsize, seed=seed)
                            _, gap, rc = prob.evaluate(th[None])
                            Ws, bs = ES.split_genome(th, len(sub), S.shape[1])
                            W, bb = np.zeros((8, S.shape[1])), np.full(8, MASKED)
                            W[sub], bb[sub] = Ws, bs                    # restricted bank: other classifiers masked
                            pol = dict(family=f"evo-{algo}", batch=b, objective=o, stat=stat, allowance_pp=allow,
                                       pca_mean=pca_mean.tolist(), pca=P.tolist(), mu=mu_s.tolist(), sd=sd_s.tolist(),
                                       W=W.tolist(), b=bb.tolist(), seed=seed,
                                       name=f"{algo} {stat} allow={allow}")
                            sh = np.zeros(8); sh[sub] = prob.shares(th)
                            row = dict(batch=b, objective=o, family=pol["family"], stat=stat, allowance_pp=allow,
                                       dev_fitness=float(fbest), dev_gap_pp=float(gap[0]), dev_rel_cost=float(rc[0]),
                                       dev_shares=sh.tolist(), history=[float(v) for v in hist[::max(1, len(hist) // 20)]])
                            search_log.append(row)
                            cands.setdefault((b, o, pol["family"]), []).append(pol)
                            log(event="evolve", seconds=round(time.time() - t0, 1),
                                **{kk: v for kk, v in row.items() if kk not in ("history", "dev_shares")},
                                shares={short(nm): round(float(s_), 3) for nm, s_ in zip(names, sh) if s_ >= 0.005})
        # PERTINENCE-style: GA over loss genes, FC head by gradient descent on classifier_validation requests,
        # fitness (measured relative cost, accuracy gap) on router_train requests, Pareto front kept
        pga_log = []
        for b in (BATCHES if "pertinence-ga" in fams else ()):
            bt_h = head_idx[ES.training_requests(len(head_idx), b, rng, target_batches=args.pga_batches)]
            bt_f = fit_idx[ES.training_requests(len(fit_idx), b, rng, target_batches=args.pga_batches)]
            A_h, A_f = ES.batch_accuracy(correct, bt_h), ES.batch_accuracy(correct, bt_f)
            for stat in STATS:
                if b == 1 and stat == "meanstd":
                    continue
                Sr = ES.pool(z, bt_h, stat)
                mu_s, sd_s = Sr.mean(0), np.maximum(Sr.std(0), 1e-6)
                S_h, S_f = (Sr - mu_s) / sd_s, (ES.pool(z, bt_f, stat) - mu_s) / sd_s
                for o in OBJECTIVES:
                    cost = np.array([evo_cost(j, b, o) for j in range(8)]) / fixed_cost(ref, b, o)
                    archive, front = ES.pertinence_ga(S_h, A_h, S_f, A_f, cost, ref, popsize=args.pga_pop,
                                                      generations=args.pga_generations, steps=args.pga_steps,
                                                      seed=int(rng.integers(1 << 31)))
                    seen = set()
                    for i in sorted(front, key=lambda i: archive[i]["rel_cost"]):
                        a_ = archive[i]
                        key_ = (round(a_["rel_cost"], 4), round(a_["gap_pp"], 3))
                        if key_ in seen:
                            continue
                        seen.add(key_)
                        W, bb = ES.split_genome(a_["theta"], 8, S_h.shape[1])
                        pol = dict(family="pertinence-ga", batch=b, objective=o, stat=stat, genes=a_["genes"],
                                   pca_mean=pca_mean.tolist(), pca=P.tolist(), mu=mu_s.tolist(), sd=sd_s.tolist(),
                                   W=W.tolist(), b=bb.tolist(), name=f"pga {stat} front#{len(seen)}")
                        cands.setdefault((b, o, "pertinence-ga"), []).append(pol)
                    pga_log.append(dict(batch=b, objective=o, stat=stat, evaluated=len(archive),
                                        archive=[dict(genes=a_["genes"], rel_cost=a_["rel_cost"], gap_pp=a_["gap_pp"])
                                                 for a_ in archive],
                                        front=[dict(rel_cost=archive[i]["rel_cost"], gap_pp=archive[i]["gap_pp"]) for i in front]))
                    log(event="pertinence", seconds=round(time.time() - t0, 1), batch=b, objective=o, stat=stat,
                        front=sorted((round(archive[i]["rel_cost"], 3), round(archive[i]["gap_pp"], 2)) for i in front))
        # lock: per batch size, objective and algorithm; candidates evaluated on the same calibration requests
        crng, bootrng = np.random.default_rng(args.seed + 11), np.random.default_rng(args.seed + 13)
        grid, locked = [], {}
        for b in BATCHES:
            bt = np.concatenate([cal_idx[make_stream(len(cal_idx), b, crng)[0]] for _ in range(1 if b == 1 else args.draws)])
            A = ES.batch_accuracy(correct, bt)
            fixed_rows = [dict(family="fixed", policy=dict(family="fixed", model=j, name=f"fixed {names[j]}"),
                               acc=100 * float(A[:, j].mean()), cost={o: fixed_cost(j, b, o) for o in OBJECTIVES},
                               shares=np.eye(8)[j].tolist()) for j in range(8)]
            for j, r in enumerate(fixed_rows):
                r["gap_pp"], r["gap_lo_pp"], r["gap_hi_pp"] = gap_ci_images(correct, bt, np.full(len(bt), j), ref, bootrng, args.boot)
            for o in OBJECTIVES:
                for fam in fams:
                    rows = []
                    for pol in cands[(b, o, fam)]:
                        ch = ES.policy_choice(pol, feats, bt)
                        c_ = np.array([evo_cost(j, b, oo) for oo in OBJECTIVES for j in range(8)]).reshape(len(OBJECTIVES), 8)
                        rows.append(dict(family=fam, policy=pol, acc=100 * float(A[np.arange(len(bt)), ch].mean()),
                                         cost={oo: float(c_[q][ch].mean()) for q, oo in enumerate(OBJECTIVES)},
                                         shares=(np.bincount(ch, minlength=8) / len(ch)).tolist()))
                        rows[-1]["gap_pp"], rows[-1]["gap_lo_pp"], rows[-1]["gap_hi_pp"] = gap_ci_images(
                            correct, bt, ch, ref, bootrng, args.boot)
                    for r in rows + fixed_rows:
                        g = dict(batch=b, objective=o, family=r["family"], name=r["policy"]["name"], acc=r["acc"],
                                 gap_pp=r["gap_pp"], gap_lo_pp=r["gap_lo_pp"], saving_pct=100 * (1 - r["cost"][o] / fixed_cost(ref, b, o)),
                                 shares=r["shares"], lock_family=fam)
                        grid.append(g)
                    best = lock_pick(rows + fixed_rows, args.lock_rule, o) or fixed_rows[ref]
                    key = f"{fam}|{b}|{o}"
                    locked[key] = dict(family=fam, batch=b, objective=o, fallback=best["family"] == "fixed",
                                       policy=best["policy"], cal_acc=best["acc"], cal_gap_pp=best["gap_pp"],
                                       cal_gap_ci_pp=[best["gap_lo_pp"], best["gap_hi_pp"]], lock_rule=args.lock_rule,
                                       predicted_saving_pct=100 * (1 - best["cost"][o] / fixed_cost(ref, b, o)),
                                       shares=best["shares"])
                    log(event="lock", key=key, fallback=locked[key]["fallback"], name=best["policy"]["name"],
                        gap=locked[key]["cal_gap_pp"], saving=locked[key]["predicted_saving_pct"])
        cal_info = dict(search=search_log, pertinence=pga_log, grid=grid, pca_k=k, lock_rule=args.lock_rule, families=list(fams))
    return locked, cal_info, P, pca_mean

def job5_comparison(path):
    """Head-batch and class-batch rows of the job 5 held-out run (its own fixed ResNet101 is the reference)."""
    path = Path(path)
    if not path.exists():
        return dict(available=False, path=str(path))
    res = json.loads(path.read_text())
    rows = []
    for key, L in res.get("locked", {}).items():
        fam, b, o, target = (key.split("|") + [""])[:4]
        if fam not in COMPARE_FAMILIES or target != "budget":
            continue
        arm = f"{fam}: {L['policy'].get('name', '')}"
        off = next((r for r in res.get("offline", []) if int(r["batch"]) == int(b) and r["arm"] == arm), None)
        tim = next((r for r in res.get("timing", []) if int(r["batch"]) == int(b) and r["arm"] == arm), None)
        rows.append(dict(family=fam, batch=int(b), objective=o, fallback=bool(L.get("fallback")),
                         setting=L["policy"].get("name", ""), gap_pp=None if off is None else off["gap_pp"],
                         saving_pct=None if tim is None else tim.get("latency_saving_pct" if o == "latency" else "energy_saving_pct")))
    return dict(available=True, path=str(path), job=res.get("job"), rows=rows)


def _sh(names, v):
    return ", ".join(f"{short(a)} {100 * x:.0f}%" for a, x in zip(names, v) if x >= 0.005)


def markdown_cal(res):
    names = res["models"]
    L = ["# Evolved batch router on the A40: calibration", "", res["label"] + ".", "",
         "Calibration accuracy: " + ", ".join(f"{short(k)} {v:.2f}%" for k, v in res["fixed_accuracy"].items()), "",
         f"Router feature engine parity {res['parity']}; VRAM {res['vram']}", "",
         "## Measured A40 cost per request (ms): fixed classifier vs router + classifier", "",
         "| B | " + " | ".join(short(nm) for nm in names) + " | router only |", "|---|" + "---|" * 9]
    t = res["cost_table"]
    for b in BATCHES:
        L.append(f"| {b} | " + " | ".join(f"{t['fixed'][str(j)][str(b)][0]:.2f} / {t['evo'][str(j)][str(b)][0]:.2f}"
                                          for j in range(8)) + f" | {t['router'][str(b)][0]:.2f} |")
    L += ["", "## Lock (router_calibration 2k): one per batch size, objective and search algorithm", "",
          "| B | objective | family | locked | cal gap vs R101 [95% CI, images] | predicted saving | shares |", "|---|---|---|---|---|---|---|"]
    for v in res["locked"].values():
        st = ("FALLBACK " if v["fallback"] else "") + v["policy"]["name"]
        L.append(f"| {v['batch']} | {v['objective']} | {v['family']} | {st} | {v['cal_gap_pp']:+.2f} pp"
                 + (f" [{v['cal_gap_ci_pp'][0]:+.2f}, {v['cal_gap_ci_pp'][1]:+.2f}]" if v.get("cal_gap_ci_pp") else "") + " | "
                 f"{v['predicted_saving_pct']:+.1f}% | {_sh(names, v['shares'])} |")
    L += ["", "## Development fit vs calibration (every evolved candidate)", "",
          "| B | objective | family | stat | allowance | dev gap | dev rel. cost | cal gap | cal saving |", "|---|---|---|---|---|---|---|---|---|"]
    cal = {(g["batch"], g["objective"], g["name"]): g for g in res["calibration"]["grid"] if g["family"] != "fixed"}
    for s in res["calibration"]["search"]:
        nm = f"{s['family'][4:]} {s['stat']} allow={s['allowance_pp']}"
        g = cal.get((s["batch"], s["objective"], nm), {})
        L.append(f"| {s['batch']} | {s['objective']} | {s['family']} | {s['stat']} | {s['allowance_pp']} | {s['dev_gap_pp']:+.2f} | "
                 f"{s['dev_rel_cost']:.3f} | {g.get('gap_pp', float('nan')):+.2f} | {g.get('saving_pct', float('nan')):+.1f}% |")
    L += ["", "## PERTINENCE-style GA (loss genes -> FC head by gradient descent): Pareto front on router_train, "
              "then calibration", "",
          "| B | objective | stat | trained heads | front (rel. cost, dev gap pp) | front on calibration (gap, saving) |",
          "|---|---|---|---|---|---|"]
    calp = {}
    for g in res["calibration"]["grid"]:
        if g["family"] == "pertinence-ga":
            calp.setdefault((g["batch"], g["objective"], g["name"].split()[1]), []).append(g)
    for r in res["calibration"].get("pertinence", []):
        fr = sorted((f["rel_cost"], f["gap_pp"]) for f in r["front"])
        cp = sorted(calp.get((r["batch"], r["objective"], r["stat"]), []), key=lambda g: -g["saving_pct"])
        L.append(f"| {r['batch']} | {r['objective']} | {r['stat']} | {r['evaluated']} | "
                 + ", ".join(f"({c:.2f}, {g:+.1f})" for c, g in fr[:8]) + " | "
                 + ", ".join(f"({g['gap_pp']:+.2f}, {g['saving_pct']:+.0f}%)" for g in cp[:8]) + " |")
    return "\n".join(L)


def markdown_heldout(res):
    names = res["models"]
    L = ["# Evolved batch router on the A40: held-out", "", res["label"] + ".", "",
         "Test accuracy: " + ", ".join(f"{short(k)} {v:.2f}%" for k, v in res["fixed_accuracy"].items()), "",
         f"VRAM {res['vram']}", "",
         "## Every lock (budget: within 1 pp of ResNet101 on calibration)", "",
         "| B | objective | family | locked | test gap [95% CI] | measured saving (its objective) | within 1 pp on test |",
         "|---|---|---|---|---|---|---|"]
    for key, v in res["locked"].items():
        b, o = v["batch"], v["objective"]
        if v["fallback"]:
            arm = f"fixed-{names[v['policy']['model']]}"
            label = f"FALLBACK to {short(names[v['policy']['model']])}"
        else:
            arm = f"{v['family']}: {o} lock ({v['policy']['name']})"
            label = v["policy"]["name"]
        off = next(r for r in res["offline"] if r["batch"] == b and r["arm"] == arm)
        tim = next(r for r in res["timing"] if r["batch"] == b and r["arm"] == arm)
        sv = tim.get("latency_saving_pct" if o == "latency" else "energy_saving_pct")
        note = " (fallback, not a routing result)" if v["fallback"] else ""
        L.append(f"| {b} | {o} | {v['family']} | {label} | {off['gap_pp']:+.2f} [{off['gap_ci'][0]:+.2f}, {off['gap_ci'][1]:+.2f}] | "
                 f"{'n/a' if sv is None else f'{sv:+.1f}%'}{note} | {'yes' if off['gap_pp'] >= -BUDGET_PP else 'NO'} |")
    L += ["", "## Accuracy and selections on the timed stream", "",
          "| B | arm | accuracy | gap [CI] | shares | predicted latency / energy saving |", "|---|---|---|---|---|---|"]
    for r in res["offline"]:
        L.append(f"| {r['batch']} | {r['arm']} | {r['accuracy']:.2f}% | {r['gap_pp']:+.2f} [{r['gap_ci'][0]:+.2f}, {r['gap_ci'][1]:+.2f}] | "
                 f"{_sh(names, r['shares'])} | {r['predicted_saving_pct']['latency']:+.1f}% / {r['predicted_saving_pct']['energy']:+.1f}% |")
    L += ["", "## Measured A40 serving (median over repeats; savings vs fixed ResNet101 in this job)", "",
          "| B | arm | latency / request (p90) | ms / image | mJ / image | latency saving | energy saving | served acc | served != offline |",
          "|---|---|---|---|---|---|---|---|---|"]
    for r in res["timing"]:
        es = r.get("energy_saving_pct")
        L.append(f"| {r['batch']} | {r['arm']} | {r['latency_ms']:.2f} ({r['latency_p90_ms']:.2f}) ms | {r['ms_per_image']:.4f} | "
                 f"{r.get('energy_mj_per_image', float('nan')):.3f} | {r['latency_saving_pct']:+.1f}% | "
                 f"{'n/a' if es is None else f'{es:+.1f}%'} | {r.get('served_accuracy', float('nan')):.2f}% | {r['mismatch']} |")
    c = res["job5"]
    L += ["", "## Job 5 batch routers on the same test set (their own job and fixed ResNet101 reference)", ""]
    if not c.get("available"):
        L.append(f"Job 5 held-out result not found at {c['path']}.")
    else:
        L += ["| B | objective | family | locked | test gap | measured saving |", "|---|---|---|---|---|---|"]
        for r in sorted(c["rows"], key=lambda r: (r["batch"], r["objective"], r["family"])):
            st = ("FALLBACK " if r["fallback"] else "") + r["setting"]
            gp = "n/a" if r["gap_pp"] is None else f"{r['gap_pp']:+.2f}"
            sv = "fallback" if r["fallback"] else ("n/a" if r["saving_pct"] is None else f"{r['saving_pct']:+.1f}%")
            L.append(f"| {r['batch']} | {r['objective']} | {r['family']} | {st} | {gp} | {sv} |")
    return "\n".join(L)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--phase", choices=("calibrate", "heldout"), required=True)
    p.add_argument("--stage-a", type=Path, required=True)
    p.add_argument("--routers2", type=Path, required=True, help="job 5 output (router checkpoint; held-out json for the comparison)")
    p.add_argument("--base", type=Path, required=True)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--families", type=lambda v: [f for f in v.split(",") if f], default=list(FAMILIES),
                   help="comma list from " + ",".join(ALL_FAMILIES))
    p.add_argument("--lock-rule", choices=LOCK_RULES, default="point")
    p.add_argument("--pca-k", type=int, default=16)
    p.add_argument("--generations", type=int, default=300)
    p.add_argument("--popsize", type=int, default=32)
    p.add_argument("--sigma", type=float, default=0.5)
    p.add_argument("--pga-pop", type=int, default=12)
    p.add_argument("--pga-generations", type=int, default=8)
    p.add_argument("--pga-steps", type=int, default=200)
    p.add_argument("--pga-batches", type=int, default=6000)
    p.add_argument("--draws", type=int, default=30)
    p.add_argument("--boot", type=int, default=1000)
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--min-seconds", type=float, default=3.0)
    p.add_argument("--warmup-seconds", type=float, default=0.5)
    p.add_argument("--cost-seconds", type=float, default=1.0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--allow-other-gpu", action="store_true")
    args = p.parse_args(argv)
    require(args.families and set(args.families) <= set(ALL_FAMILIES), f"--families must be from {ALL_FAMILIES}")
    run(args)


if __name__ == "__main__":
    sys.exit(main())
