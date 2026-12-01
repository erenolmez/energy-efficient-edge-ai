"""PC (RTX 2060) full router pipeline, PC-locked: train -> fit on development -> lock on router_calibration 2k
-> measure on the official CIFAR-100 test set (a follow-up comparison: the test set has been seen before).

Same routers and rules as job 5 (hpc/a40_routers2.py, hpc/a40_cascades.py, hpc/router_suite.py), but every
cost, threshold, table, head and lock comes from THIS PC; nothing from the A40. Labels: "PC-locked". The A40
job 5 run confirms later.

Roles: development = classifier_validation 5k + router_train 3k (thresholds, head, class tables, ablation fits);
calibration = router_calibration 2k (lock: cheapest setting within 1 pp of fixed ResNet101 per family, B and
objective, fixed classifiers compete so fallback is explicit; plus a no-loss point); test = official 10k, opened
only after the lock exists. Bank = the eight 128 px HPC checkpoints, PyTorch FP16 autocast, all resident (no
loads/evictions). One request in flight. Latency = host wall time per request; energy = NVML whole-GPU counter
(laptop GPU: indicative).

Resumable: every stage writes <output>/stages/<stage>.done; finished stages are skipped, the cost table saves
after each model / batch size, timing saves after each (batch, arm, repeat). Create <output>/STOP to stop cleanly
after the current unit. Killing the process is also safe (all writes are atomic; the current unit is redone).
"""
from __future__ import annotations

import argparse
import ctypes
import functools
import json
import os
from pathlib import Path
import shutil
import sys
import time
from types import SimpleNamespace

import numpy as np

import hpc.a40_routers2 as A2
from hpc import router_ablation as RA
from hpc.a40_serving import make_stream, summarize_times, sha256, log, write as _write


def write(path, value):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    _write(path, value)
from hpc.a40_cascades import (threshold, class_table, table_choice, accuracy_and_random, boot_ci, lock_choice,
                              OBJECTIVES, BUDGET_PP, DEV_ROLES, CAL_ROLE, SHRINK, SHORT, MID_CANDIDATES, MID_REFERENCE,
                              GRID as GRID4)
from hpc.a40_routers2 import router_net, head_net, fused_net, WIDTH, SEED, GRID as GRID5
from hpc.router_suite import OWN, BATCH_LEVEL, good_enough_choice, simulate2, request_cost2, Executor, measure_serial

NAMES = ["resnet18", "resnet34", "resnet50", "resnet101", "mobilenetv3_small", "mobilenetv3_large",
         "efficientnet_b0", "shufflenetv2_x1_0"]
REF, MNS, MNL = 3, 4, 5
BATCHES = (1, 8, 16, 32, 64, 128)
MAXB = 128
FAMILIES = ("greedy", "head-batch", "class-batch", "jump-good-enough", "cascade", "two-threshold", "jump-class")
FAMILY_LABEL = {"greedy": "ResNet8x2 greedy", "head-batch": "ResNet8x2 head, one model/batch",
                "class-batch": "ResNet8x2 class lookup (val+3k table), one model/batch",
                "jump-good-enough": "good-enough class-jump cascade", "cascade": "plain cascade MNv3-L->R101",
                "two-threshold": "two-threshold cascade", "jump-class": "class-jump cascade"}
GRID = {"greedy": GRID5["greedy"], "head-batch": GRID5["head-batch"], "class-batch": GRID5["class-batch"],
        "jump-good-enough": GRID5["jump-good-enough"], "cascade": GRID4["cascade"],
        "two-threshold": GRID4["two-threshold"], "jump-class": GRID4["jump-class"]}
STAGES = ("train", "pass_dev", "head_dev", "cost", "ablation_cal", "calibrate", "pass_test", "head_test",
          "ablation_test", "offline", "timing", "report")
REPO = Path(__file__).resolve().parents[1]
MAIN = Path(r"C:\Users\Eren\Desktop\tez\energy-efficient-edge-ai")
LABEL = ("PC-LOCKED (RTX 2060): costs, thresholds, head, tables and locks all fitted on this PC; development = "
         "classifier_validation + router_train (8k), lock on router_calibration 2k; measured on the official CIFAR-100 "
         "test 10k as a follow-up comparison (the test set has been seen before). The A40 job 5 run confirms later")


class Run:
    def __init__(self, a):
        self.a, self.out = a, a.output
        self._g, self._data, self._fused, self._ex = None, {}, None, None
        self.r_ck = self.out / "router" / f"resnet8w{WIDTH}-s{SEED}.pt"
        self.t_ck = self.out / "router" / f"tinycnn-pre40k-s{SEED}.pt"
        self.head_path = self.out / "router" / "head.pt"

    # ---- control
    def check_stop(self, where):
        if (self.out / "STOP").exists():
            log(event="stopped", where=where, note="STOP file found; resume with the launcher")
            sys.exit(0)

    def done(self, st):
        return (self.out / "stages" / f"{st}.done").exists()

    def mark(self, st, **info):
        write(self.out / "stages" / f"{st}.done", dict(info, finished=time.strftime("%Y-%m-%d %H:%M:%S")))

    # ---- GPU, bank, routers
    def gpu(self):
        if self._g:
            return self._g
        import torch
        import torch.nn.functional as F
        from hpc.scratch_recipes import make_plan
        from model_pipeline.models import create_classifier
        # No cudnn autotuning: routed sub-batches take every size 1..128, and autotuning each (model, size) shape
        # costs >10 min per process and would leak into timed windows. Same setting for every arm, fixed included.
        torch.backends.cudnn.benchmark = False
        bank = {m["architecture"]: m for m in json.loads(self.a.bank_json.read_text())}
        nets, files = [], {}
        for nm in NAMES:
            f = self.a.bank_dir / bank[nm]["file"]
            if sha256(f) != bank[nm]["sha256"]:
                sys.exit(f"Checkpoint hash mismatch: {f}")
            files[str(f)] = bank[nm]["sha256"]
            net = create_classifier(nm, pretrained=False)
            net.load_state_dict(torch.load(f, map_location="cpu", weights_only=True))
            nets.append(net.cuda().eval().to(memory_format=torch.channels_last))
        plan = make_plan()
        mu = torch.tensor(plan["normalization_mean"], device="cuda").view(1, 3, 1, 1)
        sd = torch.tensor(plan["normalization_std"], device="cuda").view(1, 3, 1, 1)

        def prep128(raw):
            y = F.interpolate(raw.permute(0, 3, 1, 2).float(), size=(128, 128), mode="bilinear", align_corners=False)
            return ((y.round_().clamp_(0, 255).div_(255) - mu) / sd).contiguous(memory_format=torch.channels_last)

        def prep32(raw):
            return (raw.permute(0, 3, 1, 2).float().div_(255) - mu) / sd

        try:
            import pynvml
            pynvml.nvmlInit()
            h = pynvml.nvmlDeviceGetHandleByIndex(0)
            energy = lambda: pynvml.nvmlDeviceGetTotalEnergyConsumption(h)
            energy()
        except Exception as exc:
            log(event="nvml_unavailable", error=repr(exc))
            energy = None
        self._g = SimpleNamespace(torch=torch, nets=nets, mu=mu, sd=sd, stream=torch.cuda.Stream(), energy=energy,
                                  prep128=prep128, prep32=prep32, files=files, gpu=torch.cuda.get_device_name(0),
                                  warmed=False)
        log(event="gpu", gpu=self._g.gpu, bank="8 resident")
        return self._g

    def router(self):
        torch = self.gpu().torch
        rn = router_net().cuda().eval()
        rn.load_state_dict(torch.load(self.r_ck, map_location="cpu", weights_only=False)["state"], strict=True)
        return rn

    def fused(self):
        if self._fused is None:
            torch = self.gpu().torch
            rn = self.router()
            hk = torch.load(self.head_path, map_location="cpu", weights_only=False)
            hd = head_net(rn.dim).cuda().eval()
            hd.load_state_dict(hk["state"])
            self._fused = fused_net(rn, hd).cuda().eval()
        return self._fused

    def executor(self):
        if self._ex is None:
            g = self.gpu()
            fused = self.fused()
            be = SimpleNamespace(stream=g.stream, prep128=g.prep128, prep32=g.prep32,
                                 bank=lambda j, x: g.nets[j](x), router=lambda key, x32: fused(x32))
            self._ex = Executor(be, REF, MNL, MAXB)
        return self._ex

    def ctx(self):
        import contextlib
        g = self.gpu(); torch = g.torch
        st = contextlib.ExitStack()
        st.enter_context(torch.inference_mode())
        st.enter_context(torch.autocast("cuda", dtype=torch.float16))
        st.enter_context(torch.cuda.stream(g.stream))
        return st

    def prewarm(self):
        """Warm CUDA/cuDNN handles and the caching allocator: every bank model at every sub-batch size 1..128
        (and the router at every B) once before anything is timed."""
        g = self.gpu()
        if g.warmed:
            return
        torch = g.torch
        imgs = self.data("dev")[0]
        raw = torch.from_numpy(np.ascontiguousarray(imgs[:MAXB])).cuda()
        t0 = time.time()
        with self.ctx():
            x = g.prep128(raw)
            for j in range(8):
                for k in range(1, MAXB + 1):
                    g.nets[j](x[:k])
            if self.head_path.exists():
                for b in BATCHES:
                    self.fused()(g.prep32(raw[:b]))
            g.stream.synchronize()
        g.warmed = True
        log(event="prewarm", seconds=round(time.time() - t0, 1))

    # ---- data
    def data(self, which):
        if which in self._data:
            return self._data[which]
        from torchvision.datasets import CIFAR100
        from hpc.clean_protocol import validate_split
        if which == "test":
            if not self.done("calibrate"):
                raise RuntimeError("Test set requested before the calibration lock exists")
            ds = CIFAR100(str(self.a.cifar), train=False, download=False)
            images, labels = np.ascontiguousarray(ds.data), np.asarray(ds.targets, int)
            assert len(labels) == 10000
            res = (images, labels, np.full(len(labels), 2), np.zeros(len(labels), bool))
        else:
            split = json.loads(self.a.split.read_text())
            ds = CIFAR100(str(self.a.cifar), train=True, download=False)
            validate_split(split, ds.targets)
            parts = [np.asarray(split["indices"][r]) for r in DEV_ROLES + (CAL_ROLE,)]
            idx = np.concatenate(parts)
            role = np.concatenate([np.full(len(p), 0 if i < len(DEV_ROLES) else 1) for i, p in enumerate(parts)])
            r3k = np.concatenate([np.full(len(p), i == DEV_ROLES.index("router_train")) for i, p in enumerate(parts)])
            res = (np.ascontiguousarray(ds.data[idx]), np.asarray(ds.targets, int)[idx], role, r3k)
        self._data[which] = res
        return res

    def arrays(self, which):
        d = np.load(self.out / "pass" / f"{which}.npz")
        r = np.load(self.out / "pass" / f"{which}_router.npz")
        labels = self.data(which)[1]
        preds = {j: d["preds"][j] for j in range(8)}
        confs = {j: d["confs"][j].astype(float) for j in range(8)}
        preds["r8w2"], confs["r8w2"] = r["rpred"], r["rconf"].astype(float)
        correct = np.concatenate([d["preds"] == labels[None], (r["rpred"] == labels)[None]], 0)
        return preds, confs, r["P"].astype(float), r["Q"], correct


def savez(path, **arrs):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.stem + ".tmp.npz")
    np.savez(tmp, **arrs)
    tmp.replace(path)


# ------------------------------------------------------------------ stages

def st_train(R):
    shutil.copyfile(R.a.split, R.out / "split_seed42.json")      # _train_classifier reads <base>/split_seed42.json
    ns = argparse.Namespace(output=R.out, base=R.out, data=R.a.cifar)
    m1 = A2._train_classifier(ns, R.r_ck, router_net, f"cifar_resnet8_w{WIDTH}")
    R.check_stop("train")
    m2 = A2._train_classifier(ns, R.t_ck, RA.tiny_net, "tinycnn48")
    write(R.out / "router" / "router.json", dict(m1, tinycnn_pre40k=m2))
    R.mark("train")


def st_pass(R, which):
    g = R.gpu(); torch = g.torch
    images, labels = R.data(which)[:2]
    rn = R.router()
    n = len(labels)
    preds, confs = np.zeros((8, n), np.int64), np.zeros((8, n), np.float32)
    feats, rconf, rpred = np.zeros((n, rn.dim), np.float32), np.zeros(n, np.float32), np.zeros(n, np.int64)
    host = torch.from_numpy(images).pin_memory()
    with torch.inference_mode(), torch.cuda.stream(g.stream):
        for a in range(0, n, MAXB):
            raw = host[a:a + MAXB].cuda(non_blocking=True)
            s = slice(a, a + len(raw))
            with torch.autocast("cuda", dtype=torch.float16):
                x = g.prep128(raw)
                for j in range(8):
                    c, p = g.nets[j](x).float().softmax(1).max(1)
                    preds[j, s], confs[j, s] = p.cpu().numpy(), c.cpu().numpy()
            f = rn.features(g.prep32(raw))                     # FP32 features for the head fit (as on the A40)
            c, p = rn.fc(f).softmax(1).max(1)
            feats[s], rconf[s], rpred[s] = f.cpu().numpy(), c.cpu().numpy(), p.cpu().numpy()
        g.stream.synchronize()
    savez(R.out / "pass" / f"{which}.npz", preds=preds, confs=confs, feats=feats, rconf=rconf, rpred=rpred)
    log(event="pass", split=which, fixed_accuracy={nm: round(100 * float((preds[j] == labels).mean()), 2) for j, nm in enumerate(NAMES)},
        router_accuracy=round(100 * float((rpred == labels).mean()), 2))
    R.mark(f"pass_{which}")


def st_head(R, which):
    g = R.gpu(); torch = g.torch
    images, labels, role = R.data(which)[:3]
    if which == "dev" and not R.head_path.exists():
        d = np.load(R.out / "pass" / "dev.npz")
        targets = np.concatenate([d["preds"] == labels[None], (d["rpred"] == labels)[None]], 0)
        head, loss = A2.train_head(d["feats"], d["rconf"].astype(float), targets, role == 0)
        tmp = R.head_path.with_suffix(".tmp")
        torch.save(dict(state={k: v.cpu() for k, v in head.state_dict().items()},
                        meta=dict(last_loss=loss, fit="development 8k (classifier_validation + router_train)")), tmp)
        tmp.replace(R.head_path)
        log(event="head", last_loss=loss)
    fused = R.fused()
    n = len(labels)
    P, Q = np.zeros((n, 9), np.float32), np.zeros((n, 100), np.float32)
    rconf, rpred = np.zeros(n, np.float32), np.zeros(n, np.int64)
    host = torch.from_numpy(images).pin_memory()
    with R.ctx():                                              # FP16 autocast, as served
        for a in range(0, n, MAXB):
            raw = host[a:a + MAXB].cuda(non_blocking=True)
            s = slice(a, a + len(raw))
            o = fused(g.prep32(raw)).float()
            q = o[:, :100].softmax(1)
            c, p = q.max(1)
            Q[s], P[s], rconf[s], rpred[s] = q.cpu().numpy(), o[:, 100:].cpu().numpy(), c.cpu().numpy(), p.cpu().numpy()
        g.stream.synchronize()
    savez(R.out / "pass" / f"{which}_router.npz", P=P, Q=Q, rconf=rconf, rpred=rpred)
    ev = role == (1 if which == "dev" else 2)
    correct = np.concatenate([np.load(R.out / "pass" / f"{which}.npz")["preds"] == labels[None], (rpred == labels)[None]], 0)
    log(event="router_outputs", split=which, own_accuracy=round(100 * float(correct[OWN][ev].mean()), 2),
        head_auroc={(NAMES[j] if j < 8 else "own"): round(A2.auroc(P[ev, j], correct[j, ev]), 3) for j in range(9)})
    R.mark(f"head_{which}")


def window(R, step, seconds, warm):
    g = R.gpu()
    with R.ctx():
        t, e, _ = measure_serial(lambda i: (step(), None)[1], 1, 1, g.energy, seconds, warm)
    return [1000 * float(np.median(t)), (e / len(t)) if e else None]


def st_cost(R):
    g = R.gpu(); torch = g.torch
    part = R.out / "cost_partial.json"
    table = json.loads(part.read_text()) if part.exists() else dict(
        first={}, sub={}, first_done=[], note="PC RTX 2060, PyTorch FP16 autocast; per request / per call: [median ms, mean mJ]")
    ex0 = R.executor()
    R.prewarm()
    raw_dev = torch.from_numpy(np.ascontiguousarray(R.data("dev")[0][:MAXB])).cuda()
    with R.ctx():
        x128 = g.prep128(raw_dev)
    g.stream.synchronize()
    rng = np.random.default_rng(R.a.seed + 101)
    for j in range(8):
        if str(j) in table["sub"]:
            continue
        rows = [None]
        for k in range(1, MAXB + 1):
            idx = np.sort(rng.choice(MAXB, k, replace=False))
            rows.append(window(R, lambda: (ex0._sub(j, idx, x128, 0), g.stream.synchronize()), R.a.cost_seconds, 0.03))
        table["sub"][str(j)] = rows
        write(part, table)
        log(event="cost_sub", model=NAMES[j], ms_1=rows[1][0], ms_128=rows[128][0])
        R.check_stop("cost")
    if "sync" not in table:
        table["sync"] = window(R, lambda: g.stream.synchronize(), 0.5, 0.05)
    for b in BATCHES:
        if str(b) in table["first_done"]:
            continue
        for key in list(range(8)) + ["r8w2"]:
            def step(key=key):
                raw = raw_dev[:b]
                ex0._first(key, raw, g.prep128(raw), b)
            table["first"].setdefault(str(key), {})[str(b)] = window(R, step, 1.0, 0.2)
        for j in range(8):
            pol = dict(family="fixed", model=j)
            table["first"].setdefault(f"fixed{j}", {})[str(b)] = window(R, lambda pol=pol: ex0.serve(pol, raw_dev[:b], b), 1.0, 0.2)
        table["first_done"].append(str(b))
        write(part, table)
        log(event="cost_first", batch=b, **{k: round(v[str(b)][0], 3) for k, v in table["first"].items()})
        R.check_stop("cost")
    # windows where the NVML counter did not advance: energy = latency x that model's median mJ/ms
    filled = 0
    for j in range(8):
        rows = table["sub"][str(j)]
        ratio = [r[1] / r[0] for r in rows[1:] if r[1]] or [None]
        for r in rows[1:]:
            if not r[1] and ratio[0] is not None:
                r[1] = r[0] * float(np.median(ratio)); filled += 1
    for key, d in table["first"].items():
        ratio = [r[1] / r[0] for r in d.values() if r[1]]
        for r in d.values():
            if not r[1] and ratio:
                r[1] = r[0] * float(np.median(ratio)); filled += 1
    if not table["sync"][1]:
        table["sync"][1] = 0.0
    table["energy_filled_from_latency"] = filled
    log(event="cost_done", energy_filled_from_latency=filled)
    write(R.out / "cost_table.json", table)
    R.mark("cost")


def train_head_quick(*a, **k):
    return A2.train_head(*a, **k)


def st_ablation(R, which):
    g = R.gpu(); torch = g.torch
    images, labels, role, r3k = R.data(which)
    bank_correct = np.load(R.out / "pass" / f"{which}.npz")["preds"] == labels[None]
    tiny = RA.tiny_net().cuda().eval()
    tiny.load_state_dict(torch.load(R.t_ck, map_location="cpu", weights_only=False)["state"], strict=True)
    abl = R.out / "ablation" / "ablation.pt"
    if which == "dev":
        res, state = RA.run_ablation(images, labels, bank_correct, dict(dev8k=role == 0, r3k=r3k), role == 1, R.fused(), tiny,
                                     head_net, g.mu, g.sd, NAMES, BATCHES, saved=None, train_head=train_head_quick)
        abl.parent.mkdir(parents=True, exist_ok=True)
        tmp = abl.with_suffix(".tmp"); torch.save(state, tmp); tmp.replace(abl)
    else:
        res, _ = RA.run_ablation(images, labels, bank_correct, {}, np.ones(len(labels), bool), R.fused(), tiny, head_net,
                                 g.mu, g.sd, NAMES, BATCHES, saved=torch.load(abl, map_location="cpu", weights_only=False))
    tag = "calibration" if which == "dev" else "test"
    write(R.out / "ablation" / f"ablation_{tag}.json", res)
    log(event="ablation", split=tag, **{k: dict(mean_auroc=round(v["mean_auroc"], 4), mean_brier=round(v["mean_brier"], 4))
                                        for k, v in res["routers"].items()})
    R.mark(f"ablation_{'cal' if which == 'dev' else 'test'}")


def cost_fns(table):
    k_ = lambda o: 0 if o == "latency" else 1
    fixed_cost = lambda j, b, o: table["first"][f"fixed{j}"][str(b)][k_(o)]

    def cost_of(pol, calls, b, o):
        if pol["family"] == "fixed":
            return fixed_cost(int(pol["model"]), b, o) / b
        return sum(request_cost2(c, b, table, o) for c in calls) / len(calls) / b
    return fixed_cost, cost_of


def st_calibrate(R):
    table = json.loads((R.out / "cost_table.json").read_text())
    if table["first"][f"fixed{REF}"]["1"][1] is None:
        sys.exit("No NVML energy in the cost table: the energy objective cannot be locked")
    fixed_cost, cost_of = cost_fns(table)
    images, labels, role, _ = R.data("dev")
    preds, confs, P, Q, correct = R.arrays("dev")
    dev, cal = role == 0, role == 1
    cost_order = [int(j) for j in np.argsort([fixed_cost(j, 1, "latency") for j in range(8)], kind="stable")]
    order_b1 = [OWN] + cost_order
    cm = confs[MNL]
    fit = dict(order=order_b1, cost_order_names=[NAMES[j] for j in cost_order])
    fit["greedy"] = {str(g_["share"]): threshold(confs["r8w2"][dev], g_["share"]) for g_ in GRID["greedy"]}
    Ttrue, _ = class_table(correct, labels, dev, shrink=SHRINK)
    fit["true_class_table"] = Ttrue.round(5).tolist()
    fit["jump-good-enough"] = {}
    for k_ in sorted({g_["keep"] for g_ in GRID["jump-good-enough"]}):
        t = threshold(cm[dev], 1 - k_)
        Tj, _ = class_table(correct[:8], preds[MNL], dev & (cm < t), shrink=SHRINK)
        for m_ in sorted({g_["margin"] for g_ in GRID["jump-good-enough"]}):
            ch = good_enough_choice(Tj, cost_order, m_)
            fit["jump-good-enough"][f"{k_}/{m_}"] = dict(t=t, choice=ch.tolist(),
                                                         classes_per_model={NAMES[j]: int((ch == j).sum()) for j in range(8)})
    fit["cascade"] = {str(g_["share"]): threshold(cm[dev], g_["share"]) for g_ in GRID["cascade"]}
    th, tm = threshold(cm[dev], MID_REFERENCE["hard"]), threshold(cm[dev], MID_REFERENCE["hard"] + MID_REFERENCE["medium"])
    di = np.flatnonzero(dev)[None]
    mid_dev = {}
    for nm in MID_CANDIDATES:
        pol = dict(family="two-threshold", first=MNL, mid=NAMES.index(nm), t_hard=th, t_mid=tm, verify=MID_REFERENCE["verify"])
        _, lab = simulate2(pol, di, preds, confs, None, REF, MNL)
        mid_dev[nm] = 100 * float(np.take_along_axis(correct[:, di], lab[None], 0).mean())
    mid = NAMES.index(max(MID_CANDIDATES, key=lambda nm: (mid_dev[nm], -cost_order.index(NAMES.index(nm)))))
    fit["mid_model"], fit["mid_dev_accuracy"] = NAMES[mid], mid_dev
    fit["two-threshold"] = {f"{g_['hard']}/{g_['medium']}": [threshold(cm[dev], g_["hard"]), threshold(cm[dev], g_["hard"] + g_["medium"])]
                            for g_ in GRID["two-threshold"]}
    fit["jump-class"] = {}
    for k_ in sorted({g_["keep"] for g_ in GRID["jump-class"]}):
        t = threshold(cm[dev], 1 - k_)
        T, _ = class_table(correct[:8], preds[MNL], dev & (cm < t))
        ch = table_choice(T, cost_order, REF)
        fit["jump-class"][str(k_)] = dict(t=t, choice=ch.tolist(), classes_per_model={NAMES[j]: int((ch == j).sum()) for j in range(8)})
    log(event="fit", mid=fit["mid_model"], cost_order=fit["cost_order_names"])

    def policies(fam):
        res = []
        for g_ in (GRID[fam] if fam != "fixed" else [dict(model=j) for j in range(8)]):
            if fam == "fixed":
                pol = dict(family="fixed", model=g_["model"], name=f"fixed {NAMES[g_['model']]}")
            elif fam == "greedy":
                pol = dict(family="greedy", router="r8w2", share=g_["share"], t=fit["greedy"][str(g_["share"])], name=f"share={g_['share']}")
            elif fam == "head-batch":
                pol = dict(family="head-batch", margin=g_["margin"], order=order_b1, name=f"margin={g_['margin']}")
            elif fam == "class-batch":
                pol = dict(family="class-batch", margin=g_["margin"], order=order_b1, table=fit["true_class_table"],
                           name=f"margin={g_['margin']}")
            elif fam == "jump-good-enough":
                f_ = fit[fam][f"{g_['keep']}/{g_['margin']}"]
                pol = dict(family="jump-class", first=MNL, t=f_["t"], choice=f_["choice"], verify=False,
                           name=f"keep={g_['keep']}, margin={g_['margin']}")
            elif fam == "cascade":
                pol = dict(family="cascade", first=MNL, share=g_["share"], t=fit[fam][str(g_["share"])], name=f"share={g_['share']}")
            elif fam == "two-threshold":
                t1, t2 = fit[fam][f"{g_['hard']}/{g_['medium']}"]
                pol = dict(family="two-threshold", first=MNL, mid=mid, t_hard=t1, t_mid=t2, verify=g_["verify"],
                           name=f"hard={g_['hard']}, medium={g_['medium']}, verify={g_['verify']}, mid={SHORT[NAMES[mid]]}")
            else:
                jf = fit[fam][str(g_["keep"])]
                pol = dict(family="jump-class", first=MNL, t=jf["t"], choice=jf["choice"], verify=g_["verify"],
                           name=f"keep={g_['keep']}, verify={g_['verify']}")
            pol["suite_family"] = fam
            res.append(pol)
        return res

    ci = np.flatnonzero(cal)
    grid_rows, locked = [], {}
    for b in BATCHES:
        crng = np.random.default_rng([R.a.seed + 11, b])
        draws = [ci[make_stream(len(ci), b, crng)[0]] for _ in range(1 if b == 1 else R.a.draws)]
        cands = {}
        for fam in FAMILIES + ("fixed",):
            cands[fam] = []
            for pol in policies(fam):
                accs, rnds, cost, shares = [], [], {o: [] for o in OBJECTIVES}, np.zeros(9)
                for bt in draws:
                    calls, lab = simulate2(pol, bt, preds, confs, P, REF, MNL, Q)
                    got, rnd = accuracy_and_random(correct, bt, lab, b == 1 or pol["family"] in BATCH_LEVEL)
                    accs.append(100 * got.mean()); rnds.append(100 * rnd.mean())
                    shares += np.bincount(lab.ravel(), minlength=9) / lab.size
                    for o in OBJECTIVES:
                        cost[o].append(cost_of(pol, calls, b, o))
                row = dict(batch=b, family=fam, policy=pol, acc=float(np.mean(accs)), random_acc=float(np.mean(rnds)),
                           cost={o: float(np.mean(cost[o])) for o in OBJECTIVES}, shares=(shares / len(draws)).tolist())
                row["lift_pp"] = row["acc"] - row["random_acc"]
                row["saving_pct"] = {o: 100 * (1 - row["cost"][o] * b / fixed_cost(REF, b, o)) for o in OBJECTIVES}
                cands[fam].append(row); grid_rows.append(row)
        ref_row = next(r for r in cands["fixed"] if r["policy"]["model"] == REF)
        for fam in cands:
            for row in cands[fam]:
                row["gap_pp"] = row["acc"] - ref_row["acc"]
        for fam in FAMILIES:
            for o in OBJECTIVES:
                for target, budget in (("budget", BUDGET_PP), ("no-loss", 0.0)):
                    best = lock_choice(cands[fam] + cands["fixed"], ref_row["acc"], o, budget) or ref_row
                    key = f"{fam}|{b}|{o}|{target}"
                    locked[key] = dict(family=fam, batch=b, objective=o, target=target, fallback=best["family"] == "fixed",
                                       policy=best["policy"], cal_acc=best["acc"], cal_gap_pp=best["gap_pp"],
                                       cal_lift_pp=best["lift_pp"], predicted_saving_pct=best["saving_pct"][o], shares=best["shares"])
                    log(event="lock", key=key, fallback=locked[key]["fallback"], name=best["policy"]["name"],
                        gap=round(best["gap_pp"], 2), saving=round(best["saving_pct"][o], 1))
        log(event="calibrate_batch_done", batch=b)
    code = {p.name: sha256(p) for p in (Path(__file__), Path(A2.__file__).with_name("router_suite.py"), Path(A2.__file__),
                                         Path(A2.__file__).with_name("router_ablation.py"), Path(A2.__file__).with_name("a40_cascades.py"))}
    files = dict(R.gpu().files)
    for p in (R.r_ck, R.t_ck, R.head_path, R.out / "ablation" / "ablation.pt", R.out / "cost_table.json"):
        files[str(p)] = sha256(p)
    cal_acc = {nm: 100 * float(correct[j, cal].mean()) for j, nm in enumerate(NAMES + ["router own answer"])}
    write(R.out / "calibration" / "lock.json", dict(phase="calibration", label="PC-locked", test_evaluated=False, gpu=R.gpu().gpu,
                                                     code_sha256=code, files=files, fit=fit, locked=locked, models=NAMES,
                                                     calibration_accuracy=cal_acc))
    write(R.out / "calibration" / "grid.json", grid_rows)
    R.mark("calibrate")


def arms_for(lock, b):
    """Timed/evaluated arms at batch b: fixed R101, MNv3-L, MNv3-S, every locked routed policy, and any
    fixed fallback model other than R101. Returns {arm: (policy, [lock keys])}."""
    arms = {f"fixed {NAMES[j]}": (dict(family="fixed", model=j, name=f"fixed {NAMES[j]}"), []) for j in (REF, MNL, MNS)}
    for key, L in lock["locked"].items():
        if L["batch"] != b:
            continue
        nm = (f"fixed {NAMES[int(L['policy']['model'])]}" if L["fallback"]
              else f"{L['family']}: {L['policy']['name']}")
        arms.setdefault(nm, (L["policy"], []))[1].append(key)
    return arms


def stream_for(R, n, b):
    return make_stream(n, b, np.random.default_rng([R.a.seed + 1, b]), None)[0]


def st_offline(R):
    lock = json.loads((R.out / "calibration" / "lock.json").read_text())
    for p, d in lock["files"].items():
        if sha256(p) != d:
            sys.exit(f"Locked file changed after the lock: {p}")
    table = json.loads((R.out / "cost_table.json").read_text())
    fixed_cost, cost_of = cost_fns(table)
    _, labels, _, _ = R.data("test")
    preds, confs, P, Q, correct = R.arrays("test")
    brng = np.random.default_rng(R.a.seed + 3)
    rows = []
    for b in BATCHES:
        bt = stream_for(R, len(labels), b)
        refc = correct[REF][bt].astype(float)
        for nm, (pol, keys) in arms_for(lock, b).items():
            calls, lab = simulate2(pol, bt, preds, confs, P, REF, MNL, Q)
            got, rnd = accuracy_and_random(correct, bt, lab, b == 1 or pol["family"] in BATCH_LEVEL)
            sh = np.bincount(lab.ravel(), minlength=9) / lab.size
            rows.append(dict(batch=b, arm=nm, policy=pol, locks=keys, accuracy=100 * float(got.mean()),
                             gap_pp=100 * float(got.mean() - refc.mean()),
                             gap_ci=[100 * v for v in boot_ci(got.astype(float) - refc, brng, R.a.boot)],
                             lift_pp=100 * float(got.mean() - rnd.mean()),
                             lift_ci=[100 * v for v in boot_ci(got.astype(float) - rnd, brng, R.a.boot)],
                             shares=sh.tolist(), models_over_5pct=int((sh > 0.05).sum()),
                             predicted_saving_pct={o: 100 * (1 - cost_of(pol, calls, b, o) * b / fixed_cost(REF, b, o)) for o in OBJECTIVES}))
            log(event="offline", batch=b, arm=nm, acc=round(rows[-1]["accuracy"], 2), gap=round(rows[-1]["gap_pp"], 2))
    write(R.out / "test" / "offline.json", dict(label=LABEL, fixed_accuracy={nm: 100 * float(correct[j].mean())
                                                                              for j, nm in enumerate(NAMES + ["router own answer"])},
                                                 rows=rows))
    R.mark("offline")


def st_timing(R):
    g = R.gpu(); torch = g.torch
    off = json.loads((R.out / "test" / "offline.json").read_text())["rows"]
    images, labels, _, _ = R.data("test")
    preds, confs, P, Q, correct = R.arrays("test")
    ex = R.executor()
    R.prewarm()
    path = R.out / "test" / "timing.jsonl"
    done = set()
    if path.exists():
        for line in path.read_text().splitlines():
            if line.strip():
                r = json.loads(line); done.add((r["batch"], r["arm"], r["repeat"]))
    torch.cuda.reset_peak_memory_stats()
    for b in BATCHES:
        bt = stream_for(R, len(labels), b)[:R.a.timing_requests]
        nb = len(bt)
        host = torch.from_numpy(np.ascontiguousarray(images[bt.reshape(-1)])).pin_memory()
        raw_dev = torch.empty((b, 32, 32, 3), dtype=torch.uint8, device="cuda")
        allp = np.stack([preds[j][bt] for j in range(8)] + [preds["r8w2"][bt]])
        arms = [(r["arm"], r["policy"]) for r in off if r["batch"] == b] + [("router-only resnet8x2+head", None)]

        def load(i):
            raw_dev.copy_(host[i * b:(i + 1) * b], non_blocking=True)
            return raw_dev

        for rep in range(R.a.repeats):
            order = list(range(len(arms)))
            np.random.default_rng([R.a.seed, b, rep]).shuffle(order)
            for o_ in order:
                nm, pol = arms[o_]
                if (b, nm, rep) in done:
                    continue
                if pol is None:
                    step = lambda i: (ex._first("r8w2", load(i), None, b), None)[1]
                else:
                    step = lambda i, pol=pol: ex.serve(pol, load(i), b)
                with R.ctx():
                    times, e, served = measure_serial(step, nb, b, g.energy, R.a.min_seconds, R.a.warmup_seconds)
                row = summarize_times(times, e, b * len(times))
                row.update(batch=b, arm=nm, repeat=rep, timed_requests=nb)
                if pol is not None:
                    _, lab = simulate2(pol, bt, preds, confs, P, REF, MNL, Q)
                    row["served_accuracy"] = 100 * float((served == labels[bt]).mean())
                    row["served_vs_offline_mismatch"] = int((served != np.take_along_axis(allp, lab[None], 0)[0]).sum())
                row["peak_alloc_gib"] = torch.cuda.max_memory_allocated() / 2 ** 30
                with open(path, "a", encoding="utf-8") as f:
                    f.write(json.dumps(row, default=float) + "\n"); f.flush(); os.fsync(f.fileno())
                log(event="timing", **{k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items()})
                R.check_stop("timing")
    free, total = torch.cuda.mem_get_info()
    write(R.out / "test" / "vram.json", dict(free_gib=free / 2 ** 30, total_gib=total / 2 ** 30,
                                             peak_allocated_gib=torch.cuda.max_memory_allocated() / 2 ** 30,
                                             resident_models=8, loads_evictions=0))
    R.mark("timing")


def st_report(R):
    lock = json.loads((R.out / "calibration" / "lock.json").read_text())
    offd = json.loads((R.out / "test" / "offline.json").read_text())
    timing = [json.loads(l) for l in (R.out / "test" / "timing.jsonl").read_text().splitlines() if l.strip()]
    vram = json.loads((R.out / "test" / "vram.json").read_text())
    abl = {t: json.loads((R.out / "ablation" / f"ablation_{t}.json").read_text()) for t in ("calibration", "test")}
    nm9 = [SHORT.get(m, m) for m in NAMES] + ["own"]
    sh = lambda v: ", ".join(f"{a} {100 * x:.0f}%" for a, x in zip(nm9, v) if x >= 0.005)
    agg = {}
    for b in BATCHES:
        by = {}
        for t in timing:
            if t["batch"] == b:
                by.setdefault(t["arm"], []).append(t)
        made = {}
        for a, rs in by.items():
            med = {k: float(np.median([r[k] for r in rs if r.get(k) is not None]))
                   for k in ("latency_ms", "latency_p90_ms", "ms_per_image", "energy_mj_per_image", "served_accuracy")
                   if any(r.get(k) is not None for r in rs)}
            made[a] = dict(med, repeats=len(rs), mismatch=max(r.get("served_vs_offline_mismatch", 0) for r in rs))
        ref = made[f"fixed {NAMES[REF]}"]
        for r in made.values():
            r["latency_saving_pct"] = 100 * (1 - r["ms_per_image"] / ref["ms_per_image"])
            r["p90_saving_pct"] = 100 * (1 - r["latency_p90_ms"] / ref["latency_p90_ms"])
            if r.get("energy_mj_per_image") and ref.get("energy_mj_per_image"):
                r["energy_saving_pct"] = 100 * (1 - r["energy_mj_per_image"] / ref["energy_mj_per_image"])
        agg[b] = made
    L = [f"# PC-locked routers on the {lock['gpu']}: full pipeline (train, lock on calibration, test follow-up)", "",
         LABEL + ".", "",
         f"Bank: eight 128 px HPC checkpoints, PyTorch FP16 autocast, all resident (peak allocated "
         f"{vram['peak_allocated_gib']:.2f} GiB of {vram['total_gib']:.1f} GiB; loads/evictions 0). Timing: one request in "
         f"flight, median over {R.a.repeats} repeats, first <= {R.a.timing_requests} requests of each test stream; "
         "accuracy and CIs over the whole 10k test stream (95% bootstrap over requests). Energy: NVML whole-GPU counter "
         "on a laptop GPU (indicative).", "",
         "Test accuracy: " + ", ".join(f"{SHORT.get(k, 'ResNet8x2 own')} {v:.2f}%" for k, v in offd["fixed_accuracy"].items()), "",
         "Calibration (2k) accuracy: " + ", ".join(f"{SHORT.get(k, 'ResNet8x2 own')} {v:.2f}%" for k, v in lock["calibration_accuracy"].items()), "",
         "## Calibration locks (router_calibration 2k; cheapest within 1 pp of ResNet101, and no-loss)", "",
         "| B | family | objective | target | locked setting | cal gap | predicted PC saving |", "|---|---|---|---|---|---|---|"]
    for v in lock["locked"].values():
        st = ("FALLBACK " if v["fallback"] else "") + v["policy"]["name"]
        L.append(f"| {v['batch']} | {FAMILY_LABEL[v['family']]} | {v['objective']} | {v['target']} | {st} | "
                 f"{v['cal_gap_pp']:+.2f} pp | {v['predicted_saving_pct']:+.1f}% |")
    L += ["", "## Test set (follow-up), per batch size: savings vs fixed ResNet101 on the same stream", "",
          "A routed row counts as a routing result only if it is not a fallback. Locks: l = latency objective, "
          "e = energy objective; 1pp = within-1-pp budget, 0 = no-loss target.", ""]
    for b in BATCHES:
        L += [f"### B = {b}", "", "| arm | locks | accuracy | gap vs R101 [95% CI] | lift vs random [CI] | latency saving (ms/img) | "
              "p90 saving | energy saving | model shares |", "|---|---|---|---|---|---|---|---|---|"]
        for o in [r for r in offd["rows"] if r["batch"] == b]:
            t = agg[b].get(o["arm"], {})
            lk = ", ".join(f"{k.split('|')[2][0]}/{'1pp' if k.split('|')[3] == 'budget' else '0'}"
                           + (f" ({k.split('|')[0]} fallback)" if lock["locked"][k]["fallback"] else "") for k in o["locks"]) or "-"
            fmt = lambda k: f"{t[k]:+.1f}%" if k in t else "-"
            L.append(f"| {o['arm']} | {lk} | {o['accuracy']:.2f}% | {o['gap_pp']:+.2f} [{o['gap_ci'][0]:+.2f}, {o['gap_ci'][1]:+.2f}] | "
                     f"{o['lift_pp']:+.2f} [{o['lift_ci'][0]:+.2f}, {o['lift_ci'][1]:+.2f}] | {fmt('latency_saving_pct')} | "
                     f"{fmt('p90_saving_pct')} | {fmt('energy_saving_pct')} | {sh(o['shares'])} |")
        ro = agg[b].get("router-only resnet8x2+head")
        if ro:
            L.append(f"\nRouter alone (ResNet8x2 + head): {ro['ms_per_image']:.4f} ms/image = "
                     f"{100 * (1 - ro['latency_saving_pct'] / 100):.1f}% of fixed ResNet101.")
        L.append("")
    for t in ("calibration", "test"):
        L += [RA.markdown(abl[t], f"Router ablation on the PC, {t} split (TinyCNN 3k-only vs TinyCNN 40k-pretrained + same head)"), ""]
    L += ["'served != offline' differences (in timing.jsonl) come from batch-dependent FP16 kernels; fixed ResNet101 shows "
          "the same effect, so small counts are not routing errors."]
    res = dict(label=LABEL, lock=lock["locked"], offline=offd, timing=agg, vram=vram, ablation=abl)
    write(R.out / "pc_full_report.json", res)
    (R.out / "pc_full_report.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L), flush=True)
    R.mark("report")


# ------------------------------------------------------------------ driver

def already_running(pidfile):
    if not pidfile.exists():
        return False
    try:
        pid = int(pidfile.read_text().strip())
    except ValueError:
        return False
    if pid == os.getpid():
        return False
    k = ctypes.windll.kernel32
    h = k.OpenProcess(0x1000, False, pid)                       # PROCESS_QUERY_LIMITED_INFORMATION
    if not h:
        return False
    code = ctypes.c_ulong()
    k.GetExitCodeProcess(h, ctypes.byref(code)); k.CloseHandle(h)
    return code.value == 259                                    # STILL_ACTIVE


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--output", type=Path, default=REPO / "artifacts" / "pc_full_v1")
    p.add_argument("--split", type=Path, default=MAIN / "artifacts" / "router6_hpc128_v1" / "development" / "split.json")
    p.add_argument("--bank-json", type=Path, default=MAIN / "artifacts" / "router6_hpc128_v1" / "development" / "bank.json")
    p.add_argument("--bank-dir", type=Path, default=MAIN / "pc_tests" / "model_pipeline" / "artifacts" / "imagenet128_hpc")
    p.add_argument("--cifar", type=Path, default=MAIN.parent / "brand_new_pearl" / "data")
    p.add_argument("--draws", type=int, default=30)
    p.add_argument("--boot", type=int, default=1000)
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--min-seconds", type=float, default=2.0)
    p.add_argument("--warmup-seconds", type=float, default=0.5)
    p.add_argument("--cost-seconds", type=float, default=0.4)
    p.add_argument("--timing-requests", type=int, default=2500)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--smoke", action="store_true", help="tiny epochs/windows to test the plumbing (results meaningless)")
    a = p.parse_args(argv)
    a.output.mkdir(parents=True, exist_ok=True)
    pidfile = a.output / "run.pid"
    if already_running(pidfile):
        sys.exit(f"Already running (pid {pidfile.read_text().strip()}); not starting a second copy")
    pidfile.write_text(str(os.getpid()))
    try:
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)   # keep the PC awake while this runs (no setting changed)
    except Exception:
        pass
    if a.smoke:
        A2.EPOCHS = 1
        A2.train_head = functools.partial(A2.train_head, epochs=3)
        RA.train_e2e = functools.partial(RA.train_e2e, epochs=1)
        RA.time_router = functools.partial(RA.time_router, iters=5, warm=2)
    R = Run(a)
    log(event="start", output=str(a.output), smoke=a.smoke, pid=os.getpid(), time=time.strftime("%Y-%m-%d %H:%M:%S"))
    steps = dict(train=lambda: st_train(R), pass_dev=lambda: st_pass(R, "dev"), head_dev=lambda: st_head(R, "dev"),
                 cost=lambda: st_cost(R), ablation_cal=lambda: st_ablation(R, "dev"), calibrate=lambda: st_calibrate(R),
                 pass_test=lambda: st_pass(R, "test"), head_test=lambda: st_head(R, "test"),
                 ablation_test=lambda: st_ablation(R, "test"), offline=lambda: st_offline(R), timing=lambda: st_timing(R),
                 report=lambda: st_report(R))
    try:
        for st in STAGES:
            if R.done(st):
                log(event="skip", stage=st)
                continue
            R.check_stop(st)
            t0 = time.time()
            log(event="stage", stage=st)
            steps[st]()
            log(event="stage_done", stage=st, minutes=round((time.time() - t0) / 60, 1))
        log(event="all_done", report=str(a.output / "pc_full_report.md"))
    finally:
        try:
            if pidfile.read_text().strip() == str(os.getpid()):
                pidfile.unlink()
        except OSError:
            pass


if __name__ == "__main__":
    sys.exit(main())
