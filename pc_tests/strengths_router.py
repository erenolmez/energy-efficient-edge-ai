"""Strengths router on the PC (RTX 2060): new heads on the ResNet8x2 backbone (class-pretrained on classifier_train 40k,
the same checkpoint as the A40/PC ResNet8x2 router), trained on development 8k (classifier_validation + router_train),
locked on router_calibration 2k (cheapest within 1 pp of ResNet101, fixed models compete, fallback explicit), then
measured on the official CIFAR-100 test 10k as a follow-up comparison (the test set has been seen before).

Heads (inputs: ResNet8x2 pooled features + its own max softmax, as the existing head):
  pairwise   28 pairs x 3-way softmax: "A right and B wrong" / "B right and A wrong" / tie.
             pv: score_j = P(j right, R101 wrong) - P(R101 right, j wrong)   (expected accuracy difference vs R101)
             pb: score_j = mean_k [P(j beats k) - P(k beats j)]              (Borda ranking over the 8)
  cheapest   8-way softmax: the cheapest model (in this B's cost order) that is right; R101 when none is right.
             score_j = P(cheapest-correct is j or a cheaper model); score_R101 = 1.
Policies:
  batch      one model per request: cheapest j (cost order) with sum_batch score_j >= sum_batch score_R101 - margin * B
  sub-batch  per image: cheapest j with score_j >= score_R101 - margin; images grouped by model (all 8, or the 2-group
             variant MNv3-L / R101)
Costs: PC cost table measured in this run (bank sub-calls, fixed models, routers). Timing: real serving loop on the
test stream; NVML energy (laptop GPU, indicative). Only accuracy, latency and energy are reported.

Stages (resumable; <output>/STOP stops cleanly): pass_dev, comp_dev, heads, router_dev, cost, calibrate, pass_test,
router_test, comp_test, offline, timing, report.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil
import sys
import time

import numpy as np

from pc_tests import pc_full_pipeline as P
from pc_tests import complementarity as CP
from hpc.a40_routers2 import head_net
from hpc.a40_cascades import accuracy_and_random, boot_ci, lock_choice, OBJECTIVES, BUDGET_PP
from hpc.router_suite import simulate2, request_cost2, Executor, measure_serial, BATCH_LEVEL
from hpc.a40_serving import make_stream, summarize_times, sha256, log

NAMES, REF, MNL, BATCHES = P.NAMES, P.REF, P.MNL, P.BATCHES
SHORT = CP.SHORT
PAIRS = [(a, b) for a in range(8) for b in range(a + 1, 8)]
_r = lambda hi, step: [round(float(x), 4) for x in np.arange(0, hi + 1e-9, step)]
# margins (dense: the first, coarser grid jumped from ~25% to ~80% MNv3-L between neighbouring settings on calibration)
GRID = {
    "pv-batch": _r(0.05, 0.0025),
    "pb-batch": _r(0.10, 0.005),
    "cc-batch": _r(0.40, 0.01),
    "pv-sub8": _r(0.30, 0.01),
    "pv-sub2": _r(0.30, 0.01),
    "cc-sub8": _r(0.50, 0.02),
}
FAMILY_LABEL = {"pv-batch": "pairwise vs R101, one model/batch", "pb-batch": "pairwise Borda ranking, one model/batch",
                "cc-batch": "cheapest-correct 8-way, one model/batch", "pv-sub8": "pairwise vs R101, sub-batches (8 models)",
                "pv-sub2": "pairwise vs R101, sub-batches (MNv3-L / R101)", "cc-sub8": "cheapest-correct, sub-batches (8 models)"}
FAMILIES = tuple(GRID)
LABEL = ("PC (RTX 2060), PC-locked: heads trained on development 8k, policies locked on router_calibration 2k with the "
         "1 pp budget vs ResNet101 (fixed classifiers compete; fallback reported as fallback), measured on the official "
         "CIFAR-100 test 10k as a follow-up comparison (seen before)")


# ------------------------------------------------------------------ heads

def cost_order(table, b, o):
    k = 0 if o == "latency" else 1
    return [int(j) for j in np.argsort([table["first"][f"fixed{j}"][str(b)][k] for j in range(8)], kind="stable")]


def cheapest_label(correct8, order):
    lab = np.full(correct8.shape[1], REF)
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


def train_ce_head(feats, conf, target, groups, dev_mask, hidden, seed=42, epochs=400):
    """MLP head (same as the existing ResNet8x2 head, wider for pairwise) with softmax CE over `groups` blocks."""
    import torch
    import torch.nn.functional as F
    torch.manual_seed(seed)
    z = torch.as_tensor(np.concatenate([feats, conf[:, None]], 1)[dev_mask], dtype=torch.float32, device="cuda")
    y = torch.as_tensor(target[dev_mask], dtype=torch.int64, device="cuda")
    if y.ndim == 1:
        y = y[:, None]
    k = groups
    # early stopping: 15% of development held out (fixed seed); keep the epoch with the lowest held-out CE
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


def strength_net(net, head, mode, order=None):
    """Fused router: outputs (n, 109) = 100 class logits + 9 scores (bank 0..7, own answer = -10, never chosen)."""
    import torch
    from torch import nn
    pa = torch.tensor([a for a, _ in PAIRS]); pb_ = torch.tensor([b for _, b in PAIRS])

    class Fused(nn.Module):
        def __init__(self):
            super().__init__()
            self.net, self.head = net, head
            self.register_buffer("pa", pa); self.register_buffer("pb", pb_)
            if order is not None:
                inv = torch.empty(8, dtype=torch.long); inv[torch.tensor(order)] = torch.arange(8)
                self.register_buffer("ordr", torch.tensor(order)); self.register_buffer("inv", inv)

        def forward(self, x):
            h = self.net.features(x)
            lg = self.net.fc(h)
            c = lg.softmax(1).max(1, keepdim=True).values
            o = self.head(torch.cat([h, c], 1)).float()
            n = len(x)
            s = torch.full((n, 9), -10.0, device=x.device)
            if mode in ("pv", "pb"):
                q = o.view(n, len(PAIRS), 3).softmax(2)
                d = q[:, :, 0] - q[:, :, 1]                          # E[c_a - c_b]
                D = torch.zeros((n, 8, 8), device=x.device)
                D[:, self.pa, self.pb] = d
                D[:, self.pb, self.pa] = -d
                s[:, :8] = D[:, :, REF] if mode == "pv" else D.sum(2) / 7
            else:
                p = o.softmax(1)
                cdf = p[:, self.ordr].cumsum(1)[:, self.inv]
                s[:, :8] = cdf
                s[:, REF] = 1.0
            return torch.cat([lg.float(), s], 1)

    return Fused()


# ------------------------------------------------------------------ run

class SRun(P.Run):
    def __init__(self, a, locks):
        super().__init__(a)
        self.r_ck, self.t_ck, self.head_path = locks / "resnet8w2-s42.pt", locks / "tinycnn-pre40k-s42.pt", locks / "head.pt"
        self._routers = None

    def routers(self):
        """key -> fused module. pv, pb share the pairwise head; cc_<b>_<o> one cheapest-correct head per cost order."""
        if self._routers is None:
            import torch
            meta = json.loads((self.out / "heads" / "heads.json").read_text())
            rs = {}
            ph = head_net(self.router().dim, hidden=128, outputs=len(PAIRS) * 3)
            ph.load_state_dict(torch.load(self.out / "heads" / "pairwise.pt", map_location="cpu", weights_only=False)["state"])
            ph = ph.cuda().eval()
            for m in ("pv", "pb"):
                rs[m] = strength_net(self.router(), ph, m).cuda().eval()
            for key, d in meta["cheapest"].items():
                hh = head_net(self.router().dim, hidden=64, outputs=8)
                hh.load_state_dict(torch.load(self.out / "heads" / f"{key}.pt", map_location="cpu", weights_only=False)["state"])
                rs[key] = strength_net(self.router(), hh.cuda().eval(), "cc", d["order"]).cuda().eval()
            self._routers = rs
        return self._routers

    def sexec(self):
        if getattr(self, "_sex", None) is None:
            from types import SimpleNamespace
            g, rs = self.gpu(), self.routers()
            fused = self.fused()
            be = SimpleNamespace(stream=g.stream, prep128=g.prep128, prep32=g.prep32, bank=lambda j, x: g.nets[j](x),
                                 router=lambda key, x32: fused(x32) if key == "r8w2" else rs[key](x32))
            self._sex = Executor(be, REF, MNL, P.MAXB)
        return self._sex

    def scores(self, which):
        d = np.load(self.out / "pass" / f"{which}_scores.npz")
        return {k: d[k].astype(float) for k in d.files}


def st_heads(R):
    images, labels, role, _ = R.data("dev")
    d = np.load(R.out / "pass" / "dev.npz")
    correct8 = d["preds"] == labels[None]
    dev = role == 0
    table = json.loads((R.out / "cost_table.json").read_text())
    import torch
    (R.out / "heads").mkdir(parents=True, exist_ok=True)
    meta = dict(fit="development 8k (classifier_validation + router_train); inputs ResNet8x2 features + max softmax",
                backbone=str(R.r_ck), backbone_sha256=sha256(R.r_ck), cheapest={})
    h, loss = train_ce_head(d["feats"], d["rconf"].astype(float), pair_targets(correct8), 3, dev, hidden=128)
    torch.save(dict(state={k: v.cpu() for k, v in h.state_dict().items()}, meta=dict(fit=loss)), R.out / "heads" / "pairwise.pt")
    meta["pairwise_fit"] = loss
    log(event="head", head="pairwise", fit=loss)
    orders = {}
    for b in BATCHES:
        for o in OBJECTIVES:
            orders.setdefault(tuple(cost_order(table, b, o)), []).append(f"{b}|{o}")
    for i, (order, uses) in enumerate(orders.items()):
        key = f"cc{i}"
        lab = cheapest_label(correct8, list(order))
        h, loss = train_ce_head(d["feats"], d["rconf"].astype(float), lab, 8, dev, hidden=64)
        torch.save(dict(state={k: v.cpu() for k, v in h.state_dict().items()}, meta=dict(fit=loss)), R.out / "heads" / f"{key}.pt")
        meta["cheapest"][key] = dict(order=list(order), order_names=[SHORT[j] for j in order], used_for=uses, fit=loss,
                                     dev_label_share={SHORT[j]: round(float((lab[dev] == j).mean()), 4) for j in range(8)})
        log(event="head", head=key, order=[SHORT[j] for j in order], fit=loss)
    P.write(R.out / "heads" / "heads.json", meta)
    R.mark("heads")


def st_router_pass(R, which):
    g = R.gpu(); torch = g.torch
    images = R.data(which)[0]
    rs = R.routers()
    n = len(images)
    out = {k: np.zeros((n, 9), np.float32) for k in rs}
    host = torch.from_numpy(images).pin_memory()
    with R.ctx():                                              # FP16 autocast, as served
        for a in range(0, n, P.MAXB):
            raw = host[a:a + P.MAXB].cuda(non_blocking=True)
            x32 = g.prep32(raw)
            for k, m in rs.items():
                out[k][a:a + len(raw)] = m(x32)[:, 100:].float().cpu().numpy()
        g.stream.synchronize()
    P.savez(R.out / "pass" / f"{which}_scores.npz", **out)
    R.mark(f"router_{which}")


def st_router_cost(R):
    """Fresh PC cost table (bank sub-calls, fixed models, ResNet8x2 router) + the new routers' first-stage cost."""
    table = json.loads((R.out / "cost_table.json").read_text())
    if "strength_routers" in table:
        return
    g = R.gpu(); torch = g.torch
    ex = R.sexec()
    raw_dev = torch.from_numpy(np.ascontiguousarray(R.data("dev")[0][:P.MAXB])).cuda()
    with R.ctx():
        for b in BATCHES:
            for k, m in R.routers().items():
                m(g.prep32(raw_dev[:b]))
        g.stream.synchronize()
    for k in R.routers():
        for b in BATCHES:
            table["first"].setdefault(k, {})[str(b)] = P.window(R, lambda k=k, b=b: ex._first(k, raw_dev[:b], None, b), 1.0, 0.2)
        log(event="router_cost", key=k, **{str(b): round(table["first"][k][str(b)][0], 3) for b in BATCHES})
    for key, d in table["first"].items():                     # NVML did not advance: energy from latency x median mJ/ms
        ratio = [r[1] / r[0] for r in d.values() if r[1]]
        for r in d.values():
            if not r[1] and ratio:
                r[1] = r[0] * float(np.median(ratio))
    table["strength_routers"] = sorted(R.routers())
    P.write(R.out / "cost_table.json", table)


def policies(fam, b, o, table, meta):
    order = cost_order(table, b, o)
    cc = next(k for k, d in meta["cheapest"].items() if f"{b}|{o}" in d["used_for"])
    res = []
    for m in GRID[fam]:
        if fam.endswith("batch"):
            router = {"pv-batch": "pv", "pb-batch": "pb", "cc-batch": cc}[fam]
            pol = dict(family="head-batch", router=router, margin=m, order=order, name=f"margin={m}")
        else:
            router = cc if fam == "cc-sub8" else "pv"
            ordr = [MNL, REF] if fam == "pv-sub2" else order
            pol = dict(family="head-8way", router=router, margin=m, order=ordr, name=f"margin={m}")
        pol["suite_family"] = fam
        res.append(pol)
    return res


def cost_fns(table):
    k_ = lambda o: 0 if o == "latency" else 1
    fixed_cost = lambda j, b, o: table["first"][f"fixed{j}"][str(b)][k_(o)]

    def cost_of(pol, calls, b, o):
        if pol["family"] == "fixed":
            return fixed_cost(int(pol["model"]), b, o) / b
        return sum(request_cost2(c, b, table, o) for c in calls) / len(calls) / b
    return fixed_cost, cost_of


def arrays(R, which):
    labels = R.data(which)[1]
    d = np.load(R.out / "pass" / f"{which}.npz")
    preds = {j: d["preds"][j] for j in range(8)}
    confs = {j: d["confs"][j].astype(float) for j in range(8)}
    S = R.scores(which)
    for k in S:
        preds[k], confs[k] = np.zeros(len(labels), int), np.ones(len(labels))   # unused: no own answer
    correct = np.concatenate([d["preds"] == labels[None], np.zeros((1, len(labels)), bool)], 0)
    return preds, confs, S, correct


def evaluate(pol, bt, preds, confs, S, correct):
    calls, lab = simulate2(pol, bt, preds, confs, S, REF, MNL)
    got, rnd = accuracy_and_random(correct, bt, lab, bt.shape[1] == 1 or pol["family"] in BATCH_LEVEL)
    return calls, lab, got, rnd


def st_calibrate(R):
    table = json.loads((R.out / "cost_table.json").read_text())
    meta = json.loads((R.out / "heads" / "heads.json").read_text())
    fixed_cost, cost_of = cost_fns(table)
    _, labels, role, _ = R.data("dev")
    preds, confs, S, correct = arrays(R, "dev")
    ci = np.flatnonzero(role == 1)
    grid_rows, locked = [], {}
    for b in BATCHES:
        crng = np.random.default_rng([R.a.seed + 11, b])
        draws = [ci[make_stream(len(ci), b, crng)[0]] for _ in range(1 if b == 1 else R.a.draws)]
        for o in OBJECTIVES:
            cands = {}
            fams = FAMILIES + ("fixed",)
            for fam in fams:
                cands[fam] = []
                pols = ([dict(family="fixed", model=j, name=f"fixed {NAMES[j]}") for j in range(8)] if fam == "fixed"
                        else policies(fam, b, o, table, meta))
                for pol in pols:
                    accs, cost, shares = [], [], np.zeros(9)
                    for bt in draws:
                        calls, lab, got, _ = evaluate(pol, bt, preds, confs, S, correct)
                        accs.append(100 * got.mean()); cost.append(cost_of(pol, calls, b, o))
                        shares += np.bincount(lab.ravel(), minlength=9) / lab.size
                    row = dict(batch=b, objective=o, family=fam, policy=pol, acc=float(np.mean(accs)),
                               cost={o: float(np.mean(cost))}, shares=(shares / len(draws)).tolist())
                    row["saving_pct"] = 100 * (1 - row["cost"][o] * b / fixed_cost(REF, b, o))
                    cands[fam].append(row); grid_rows.append(row)
            ref_row = next(r for r in cands["fixed"] if r["policy"]["model"] == REF)
            for fam in cands:
                for row in cands[fam]:
                    row["gap_pp"] = row["acc"] - ref_row["acc"]
            for fam in FAMILIES:
                best = lock_choice(cands[fam] + cands["fixed"], ref_row["acc"], o, BUDGET_PP) or ref_row
                key = f"{fam}|{b}|{o}"
                L = dict(family=fam, batch=b, objective=o, fallback=best["family"] == "fixed", policy=best["policy"],
                         cal_acc=best["acc"], cal_gap_pp=best["gap_pp"], predicted_saving_pct=best["saving_pct"],
                         shares=best["shares"], forced=None)
                if L["fallback"]:     # shown anyway, labelled forced: cheapest routed setting within 1 pp, else most accurate
                    rows = cands[fam]
                    ok = [r for r in rows if r["gap_pp"] >= -BUDGET_PP - 1e-9]
                    fb = min(ok, key=lambda r: (r["cost"][o], -r["acc"])) if ok else max(rows, key=lambda r: r["acc"])
                    L["forced"] = dict(policy=fb["policy"], cal_acc=fb["acc"], cal_gap_pp=fb["gap_pp"],
                                       predicted_saving_pct=fb["saving_pct"], within_budget=bool(ok), shares=fb["shares"])
                locked[key] = L
                log(event="lock", key=key, fallback=L["fallback"], name=best["policy"]["name"], gap=round(best["gap_pp"], 2),
                    saving=round(best["saving_pct"], 1))
    files = dict(R.gpu().files)
    for p in [R.r_ck, R.out / "cost_table.json", R.out / "heads" / "pairwise.pt"] + \
             [R.out / "heads" / f"{k}.pt" for k in meta["cheapest"]]:
        files[str(p)] = sha256(p)
    cal_acc = {SHORT[j]: 100 * float(correct[j, ci].mean()) for j in range(8)}
    P.write(R.out / "calibration" / "lock.json", dict(phase="calibration", label=LABEL, test_evaluated=False,
                                                       gpu=R.gpu().gpu, files=files, locked=locked, calibration_accuracy=cal_acc,
                                                       code_sha256={Path(__file__).name: sha256(Path(__file__))}))
    P.write(R.out / "calibration" / "grid.json", grid_rows)
    R.mark("calibrate")


def arms(lock, b):
    """Timed arms at B: fixed R101, fixed MNv3-L, each family's lock (fallback -> that fixed model) and, for fallback
    families, the forced routed setting (shown, labelled forced, not a routing win)."""
    A = {f"fixed {SHORT[j]}": dict(family="fixed", model=j, name=f"fixed {NAMES[j]}") for j in (REF, MNL)}
    keys = {}
    for key, L in lock["locked"].items():
        if L["batch"] != b:
            continue
        fam, o = L["family"], L["objective"]
        if L["fallback"]:
            nm = f"fixed {SHORT[int(L['policy']['model'])]}"
            A.setdefault(nm, L["policy"]); keys.setdefault(nm, []).append(f"{o[0]} ({fam} fallback)")
            f = L["forced"]
            nm = f"{fam} (forced): {f['policy']['name']}"
            A.setdefault(nm, f["policy"]); keys.setdefault(nm, []).append(f"{o[0]} forced")
        else:
            nm = f"{fam}: {L['policy']['name']}"
            A.setdefault(nm, L["policy"]); keys.setdefault(nm, []).append(o[0])
    return A, keys


def st_offline(R):
    lock = json.loads((R.out / "calibration" / "lock.json").read_text())
    for p, d in lock["files"].items():
        if sha256(p) != d:
            sys.exit(f"Locked file changed after the lock: {p}")
    table = json.loads((R.out / "cost_table.json").read_text())
    fixed_cost, cost_of = cost_fns(table)
    _, labels, _, _ = R.data("test")
    preds, confs, S, correct = arrays(R, "test")
    brng = np.random.default_rng(R.a.seed + 3)
    rows = []
    for b in BATCHES:
        bt = P.stream_for(R, len(labels), b)
        refc = correct[REF][bt].astype(float)
        A, keys = arms(lock, b)
        for nm, pol in A.items():
            calls, lab, got, _ = evaluate(pol, bt, preds, confs, S, correct)
            sh = np.bincount(lab.ravel(), minlength=9) / lab.size
            sizes = [sum(1 for m, k in c[1] if k > 0) for c in calls]
            rows.append(dict(batch=b, arm=nm, policy=pol, locks=keys.get(nm, []), accuracy=100 * float(got.mean()),
                             gap_pp=100 * float(got.mean() - refc.mean()),
                             gap_ci=[100 * v for v in boot_ci(got.astype(float) - refc, brng, R.a.boot)],
                             shares=sh.tolist(), mean_bank_calls=float(np.mean(sizes)) if pol["family"] != "fixed" else 1.0,
                             predicted_saving_pct={o: 100 * (1 - cost_of(pol, calls, b, o) * b / fixed_cost(REF, b, o))
                                                   for o in OBJECTIVES}))
            log(event="offline", batch=b, arm=nm, acc=round(rows[-1]["accuracy"], 2), gap=round(rows[-1]["gap_pp"], 2))
    P.write(R.out / "test" / "offline.json", dict(label=LABEL, fixed_accuracy={SHORT[j]: 100 * float(correct[j].mean())
                                                                                for j in range(8)}, rows=rows))
    R.mark("offline")


def st_timing(R):
    g = R.gpu(); torch = g.torch
    off = json.loads((R.out / "test" / "offline.json").read_text())["rows"]
    images, labels, _, _ = R.data("test")
    preds, confs, S, correct = arrays(R, "test")
    ex = R.sexec()
    R.prewarm()
    with R.ctx():
        raw = torch.from_numpy(np.ascontiguousarray(images[:P.MAXB])).cuda()
        for b in BATCHES:
            for m in R.routers().values():
                m(g.prep32(raw[:b]))
        g.stream.synchronize()
    path = R.out / "test" / "timing.jsonl"
    done = set()
    if path.exists():
        for line in path.read_text().splitlines():
            if line.strip():
                r = json.loads(line); done.add((r["batch"], r["arm"], r["repeat"]))
    torch.cuda.reset_peak_memory_stats()
    allp_full = np.stack([preds[j] for j in range(8)] + [np.full(len(labels), -1)])
    for b in BATCHES:
        bt = P.stream_for(R, len(labels), b)[:max(1, R.a.timing_images // b)]
        nb = len(bt)
        host = torch.from_numpy(np.ascontiguousarray(images[bt.reshape(-1)])).pin_memory()
        raw_dev = torch.empty((b, 32, 32, 3), dtype=torch.uint8, device="cuda")
        A = [(r["arm"], r["policy"]) for r in off if r["batch"] == b] + [("router only (pairwise)", None)]

        def load(i):
            raw_dev.copy_(host[i * b:(i + 1) * b], non_blocking=True)
            return raw_dev

        for rep in range(R.a.repeats):
            order = list(range(len(A)))
            np.random.default_rng([R.a.seed, b, rep]).shuffle(order)
            for o_ in order:
                nm, pol = A[o_]
                if (b, nm, rep) in done:
                    continue
                if pol is None:
                    step = lambda i: (ex._first("pv", load(i), None, b), None)[1]
                else:
                    step = lambda i, pol=pol: ex.serve(pol, load(i), b)
                with R.ctx():
                    times, e, served = measure_serial(step, nb, b, g.energy, R.a.min_seconds, R.a.warmup_seconds)
                row = summarize_times(times, e, b * len(times))
                row.update(batch=b, arm=nm, repeat=rep, timed_requests=nb)
                if pol is not None:
                    _, lab = simulate2(pol, bt, preds, confs, S, REF, MNL)
                    row["served_accuracy"] = 100 * float((served == labels[bt]).mean())
                    row["served_vs_offline_mismatch"] = int((served != allp_full[lab, bt]).sum())
                row["peak_alloc_gib"] = torch.cuda.max_memory_allocated() / 2 ** 30
                with open(path, "a", encoding="utf-8") as f:
                    f.write(json.dumps(row, default=float) + "\n"); f.flush(); os.fsync(f.fileno())
                log(event="timing", **{k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items()})
                R.check_stop("timing")
    free, total = torch.cuda.mem_get_info()
    P.write(R.out / "test" / "vram.json", dict(free_gib=free / 2 ** 30, total_gib=total / 2 ** 30,
                                               peak_allocated_gib=torch.cuda.max_memory_allocated() / 2 ** 30,
                                               resident_models=8, loads_evictions=0))
    R.mark("timing")


def st_comp(R, which):
    _, labels, role, _ = R.data("dev")
    d = np.load(R.out / "pass" / "dev.npz")
    if which == "dev":
        res = dict(development=CP.analyse(d["preds"], d["confs"], labels, eval_mask=role == 0),
                   calibration=CP.analyse(d["preds"], d["confs"], labels, fit_mask=role == 0, eval_mask=role == 1),
                   stability_dev_vs_cal=CP.class_stability(d["preds"], labels, role == 0, role == 1))
        md = [CP.markdown(res["development"], "Development 8k (classifier_validation + router_train)"),
              CP.markdown(res["calibration"], "Calibration 2k (router_calibration)"),
              CP.stability_markdown(res["stability_dev_vs_cal"], "Per-class strengths: development (A) vs calibration (B)")]
    else:
        _, tl, _, _ = R.data("test")
        t = np.load(R.out / "pass" / "test.npz")
        # class table for the out-of-sample true-class oracle: fitted on development 8k, applied to test
        allp = np.concatenate([d["preds"][:, role == 0], t["preds"]], 1)
        allc = np.concatenate([d["confs"][:, role == 0], t["confs"]], 1)
        alll = np.concatenate([labels[role == 0], tl])
        fit = np.arange(len(alll)) < (role == 0).sum()
        res = dict(test=CP.analyse(allp, allc, alll, fit_mask=fit, eval_mask=~fit),
                   stability_dev_vs_test=CP.class_stability(allp, alll, fit, ~fit))
        md = [CP.markdown(res["test"], "Test 10k (follow-up; seen before)"),
              CP.stability_markdown(res["stability_dev_vs_test"], "Per-class strengths: development 8k (A) vs test 10k (B)")]
    P.write(R.out / "complementarity" / f"complementarity_{which}.json", res)
    (R.out / "complementarity" / f"complementarity_{which}.md").write_text("\n\n".join(md) + "\n", encoding="utf-8")
    R.mark(f"comp_{which}")


def st_report(R):
    lock = json.loads((R.out / "calibration" / "lock.json").read_text())
    offd = json.loads((R.out / "test" / "offline.json").read_text())
    timing = [json.loads(l) for l in (R.out / "test" / "timing.jsonl").read_text().splitlines() if l.strip()]
    vram = json.loads((R.out / "test" / "vram.json").read_text())
    nm9 = SHORT + ["own"]
    sh = lambda v: ", ".join(f"{a} {100 * x:.0f}%" for a, x in zip(nm9, v) if x >= 0.005)
    L = [f"# Strengths router on the PC ({lock['gpu']})", "", LABEL + ".", "",
         f"Bank: eight 128 px HPC checkpoints, PyTorch FP16 autocast, all resident (peak allocated "
         f"{vram['peak_allocated_gib']:.2f} GiB of {vram['total_gib']:.1f} GiB; loads/evictions 0). Router backbone: "
         "ResNet8x2 class-pretrained on classifier_train 40k (unchanged); new heads trained on development 8k. Timing: "
         f"one request in flight, median of {R.a.repeats} repeats over the first ~{R.a.timing_images} test images of each "
         "stream; accuracy over the whole 10k test stream (95% bootstrap CI over requests). Energy: NVML whole-GPU counter "
         "(laptop GPU, indicative). Savings are against fixed ResNet101 measured in the same session.", "",
         "Test accuracy: " + ", ".join(f"{k} {v:.2f}%" for k, v in offd["fixed_accuracy"].items()), "",
         "## Calibration locks (router_calibration 2k; cheapest within 1 pp of ResNet101; fixed classifiers compete)", "",
         "| B | family | objective | locked | cal gap | predicted PC saving |", "|---|---|---|---|---|---|"]
    for v in lock["locked"].values():
        if v["fallback"]:
            f = v["forced"]
            st = (f"FALLBACK to fixed {SHORT[int(v['policy']['model'])]} (forced routed setting {f['policy']['name']}: "
                  f"cal gap {f['cal_gap_pp']:+.2f} pp, predicted {f['predicted_saving_pct']:+.1f}%)")
        else:
            st = v["policy"]["name"]
        L.append(f"| {v['batch']} | {FAMILY_LABEL[v['family']]} | {v['objective']} | {st} | {v['cal_gap_pp']:+.2f} pp | "
                 f"{v['predicted_saving_pct']:+.1f}% |")
    L += ["", "## Test set (follow-up): savings vs fixed ResNet101 on the same stream", "",
          "Locks column: l = latency lock, e = energy lock; 'forced' rows are fallback cases shown anyway and are not "
          "routing wins.", ""]
    for b in BATCHES:
        by = {}
        for t in timing:
            if t["batch"] == b:
                by.setdefault(t["arm"], []).append(t)
        med = {a: {k: float(np.median([r[k] for r in rs if r.get(k) is not None])) for k in
                   ("ms_per_image", "latency_p90_ms", "energy_mj_per_image") if any(r.get(k) is not None for r in rs)}
               for a, rs in by.items()}
        mism = {a: max(r.get("served_vs_offline_mismatch", 0) for r in rs) for a, rs in by.items()}
        ref = med.get(f"fixed {SHORT[REF]}", {})
        sv = lambda a, k: (f"{100 * (1 - med[a][k] / ref[k]):+.1f}%" if a in med and k in med[a] and ref.get(k) else "-")
        L += [f"### B = {b}", "", "| arm | locks | accuracy | gap vs R101 [95% CI] | latency saving (ms/img) | p90 saving | "
              "energy saving | model shares | served != offline |", "|---|---|---|---|---|---|---|---|---|"]
        for o in [r for r in offd["rows"] if r["batch"] == b]:
            L.append(f"| {o['arm']} | {', '.join(o['locks']) or '-'} | {o['accuracy']:.2f}% | {o['gap_pp']:+.2f} "
                     f"[{o['gap_ci'][0]:+.2f}, {o['gap_ci'][1]:+.2f}] | {sv(o['arm'], 'ms_per_image')} | "
                     f"{sv(o['arm'], 'latency_p90_ms')} | {sv(o['arm'], 'energy_mj_per_image')} | {sh(o['shares'])} | "
                     f"{mism.get(o['arm'], '-')} |")
        a = "router only (pairwise)"
        if a in med:
            L.append(f"| {a} | - | - | - | {sv(a, 'ms_per_image')} | {sv(a, 'latency_p90_ms')} | {sv(a, 'energy_mj_per_image')} | - | - |")
        L.append("")
    (R.out / "strengths_report.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    R.mark("report")


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--locks", type=Path, default=P.REPO / "pc_locks")
    p.add_argument("--output", type=Path, default=P.REPO / "artifacts" / "strengths_v1")
    p.add_argument("--reuse-dev-pass", type=Path, default=P.REPO / "artifacts" / "pc_extra_locks_v1" / "pass" / "dev.npz")
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--timing-images", type=int, default=2048)
    p.add_argument("--min-seconds", type=float, default=2.0)
    p.add_argument("--warmup-seconds", type=float, default=0.5)
    p.add_argument("--until", default="report")
    a0 = p.parse_args(argv)
    a = argparse.Namespace(
        output=a0.output, split=P.MAIN / "artifacts" / "router6_hpc128_v1" / "development" / "split.json",
        bank_json=P.MAIN / "artifacts" / "router6_hpc128_v1" / "development" / "bank.json",
        bank_dir=P.MAIN / "pc_tests" / "model_pipeline" / "artifacts" / "imagenet128_hpc",
        cifar=P.MAIN.parent / "brand_new_pearl" / "data", draws=30, boot=1000, cost_seconds=0.3, seed=0,
        repeats=a0.repeats, timing_images=a0.timing_images, min_seconds=a0.min_seconds, warmup_seconds=a0.warmup_seconds)
    a.output.mkdir(parents=True, exist_ok=True)
    R = SRun(a, a0.locks)
    if not R.done("pass_dev"):
        src = a0.reuse_dev_pass
        lockf = src.parents[1] / "calibration" / "lock.json"
        if src.exists() and json.loads(lockf.read_text())["files"].get(str(R.r_ck)) == sha256(R.r_ck):
            (a.output / "pass").mkdir(parents=True, exist_ok=True)
            shutil.copyfile(src, a.output / "pass" / "dev.npz")
            R.mark("pass_dev", reused=str(src), router_sha256=sha256(R.r_ck))
            log(event="pass_dev_reused", src=str(src))
        else:
            P.st_pass(R, "dev")
    stages = [("comp_dev", lambda: st_comp(R, "dev")), ("cost", lambda: P.st_cost(R)), ("heads", lambda: st_heads(R)),
              ("router_dev", lambda: st_router_pass(R, "dev")), ("router_cost", None), ("calibrate", lambda: st_calibrate(R)),
              ("pass_test", lambda: P.st_pass(R, "test")), ("router_test", lambda: st_router_pass(R, "test")),
              ("comp_test", lambda: st_comp(R, "test")), ("offline", lambda: st_offline(R)), ("timing", lambda: st_timing(R)),
              ("report", lambda: st_report(R))]
    for st, fn in stages:
        if st == "router_cost":
            st_router_cost(R)                     # adds the new routers to the cost table (idempotent)
        elif not R.done(st):
            log(event="stage", stage=st)
            fn()
        if st == a0.until:
            break
    log(event="finished", until=a0.until)


if __name__ == "__main__":
    sys.exit(main())
