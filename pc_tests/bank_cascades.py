"""Cascade BASELINES on the same banks, references and protocol as pc_tests/bank_lcnet_dino.py (PC, offline).

Cascades run a bank model first, so they are baselines, not before-inference routers.
  per-image cascade  cheap model c on the whole request; images with max softmax < t go to the escalation model e
                     as one sub-batch of k images. Cost = B x c(B) + k x e(k), where e(k) is the A40 per-image cost at
                     batch k (log-linear interpolation between the B1/8/16/32/64/128 table points, an estimate for k
                     between them).
  batch rerun        one model per request: c on the whole request; if the request's mean max softmax < t, the whole
                     request reruns on e. Cost = B x (c(B) + e(B)) for rerun requests. B >= 8 (at B1 it equals the
                     per-image cascade).
Cheap first: MNv3-L, LCNet-075, MobileViT-S (when in the bank). Escalation: R101, DINO-RN50 (when in the bank).
Thresholds: the escalated share on development 8k from 5% to 95% (step 5%). Lock on router_calibration 2k: the cheapest
setting within 1 pp of the reference; fixed classifiers (bank + reference) compete; fallback reported as fallback.
Test 10k as a follow-up. Random-mix control: the same number of escalated images per request (per-image) or the same
share of rerun requests (batch), chosen at random; the cost is identical.
"""
from __future__ import annotations

import json
import time

import numpy as np

from pc_tests import bank_lcnet_dino as X

CHEAP = (X.NAMES.index("MNv3-L"), X.LCN, X.VIT)
ESC = (X.R101, X.DINO)
SHARES = np.round(np.arange(0.05, 0.951, 0.05), 2)


def confs(split):
    """(17, n) max softmax, same order as X.bank."""
    def msm(z):
        z = z.astype(np.float32); z = z - z.max(1, keepdims=True); p = np.exp(z)
        return (p.max(1) / p.sum(1))
    cx = np.load(X.ART / f"cx_pc_v1/{split}.npz")
    out = [msm(cx["logits"][j]) for j in range(8)]
    for f in (f"scratch32_diversity_v1/vit_{split}.npz", f"pretrained_bank_v1/lcnet075_{split}.npz",
              f"pretrained_bank_v1/dino_rn50_{split}.npz", *[f"pretrained_bank_v1/{x}_{split}.npz" for x, _, _ in X.EXTRA]):
        out.append(msm(np.load(X.ART / f)["logits"][0]))
    return np.stack(out)


def per_k_cost(costs):
    """o -> (17, 129) cost of a request of k images (k = 0..128), log-linear in k between table points."""
    bs = np.array(X.BATCHES, float)
    out = {}
    for o in range(2):
        tab = np.stack([costs[b][o] for b in X.BATCHES], 1)             # 17 x 6 per-image
        k = np.arange(1, 129, dtype=float)
        per = np.stack([np.interp(np.log(k), np.log(bs), tab[m]) for m in range(X.M)])
        out[o] = np.concatenate([np.zeros((X.M, 1)), per * k], 1)
    return out


def run():
    costs, note = X.model_costs()
    kc = per_k_cost(costs)
    C = {s: X.bank(s) for s in ("dev", "test")}
    Q = {s: confs(s) for s in ("dev", "test")}
    cdev, _, role = C["dev"]; ctest = C["test"][0]
    dev_idx, cal_idx = np.flatnonzero(role == 0), np.flatnonzero(role == 1)
    test_idx = np.arange(ctest.shape[1])
    rows = []
    for vname, cols in X.VARIANTS.items():
        for b in X.BATCHES:
            bt_cal = [cal_idx[x] for x in X.draws(np.arange(len(cal_idx)), b, X.CAL_DRAWS, 7 + b)]
            bt_test = [test_idx[x] for x in X.draws(test_idx, b, X.TEST_DRAWS, 99 + b)]
            bt_dev = [dev_idx[x] for x in X.draws(np.arange(len(dev_idx)), b, 5, 1000 + b)]
            for o in X.OBJS:
                oi = X.OBJS.index(o)
                allm = sorted(set(cols) | set(X.REFS.values()))

                def fixed(m, bts, corr):
                    return 100 * np.mean([corr[m, bt].mean() for bt in bts]), costs[b][oi][m]
                fcal = {m: fixed(m, bt_cal, cdev) for m in allm}
                ftest = {m: fixed(m, bt_test, ctest) for m in allm}
                for kind in ("image", "batch"):
                    if kind == "batch" and b == 1:
                        continue
                    arms = []                                              # (name, c, e, t)
                    for c in CHEAP:
                        for e in ESC:
                            if c not in cols or e not in cols:
                                continue
                            if kind == "image":
                                ts = np.quantile(Q["dev"][c][dev_idx], SHARES)
                            else:
                                ts = np.quantile(np.concatenate([Q["dev"][c][bt].mean(1) for bt in bt_dev]), SHARES)
                            arms += [(f"{X.NAMES[c]}->{X.NAMES[e]} esc~{q:.2f}", c, e, t) for q, t in zip(SHARES, ts)]

                    def ev(arm, bts, corr, conf, rng=None):
                        _, c, e, t = arm
                        got = cost = n = esc = rnd = 0.0
                        for bt in bts:
                            if kind == "image":
                                m = conf[c][bt] < t                         # nb x B
                                ok = np.where(m, corr[e][bt], corr[c][bt])
                                k = m.sum(1)
                                cost += (b * costs[b][oi][c] + kc[oi][e][k]).sum() / b
                                if rng is not None:
                                    if b == 1:                              # one image per request: shuffle over images
                                        rm = rng.permutation(m[:, 0])[:, None]
                                    else:                                   # same k per request, random images
                                        rm = np.argsort(rng.random(m.shape), 1) < k[:, None]
                                    rnd += np.where(rm, corr[e][bt], corr[c][bt]).sum()
                            else:
                                m = (conf[c][bt].mean(1) < t)[:, None].repeat(b, 1)
                                ok = np.where(m, corr[e][bt], corr[c][bt])
                                cost += (costs[b][oi][c] + m[:, 0] * costs[b][oi][e]).sum()
                                if rng is not None:
                                    rm = rng.permutation(m[:, 0])[:, None].repeat(b, 1)
                                    rnd += np.where(rm, corr[e][bt], corr[c][bt]).sum()
                            got += ok.sum(); esc += m.sum(); n += m.size
                        # cost accumulates the per-image cost of each request; n / b = number of requests
                        r = dict(acc=100 * got / n, cost=cost / (n / b), esc=esc / n)
                        if rng is not None:
                            r["random_acc"] = 100 * rnd / n
                        return r
                    cal = [ev(a, bt_cal, cdev, Q["dev"]) for a in arms]
                    for rname, ref in X.REFS.items():
                        ref_acc, ref_cost = fcal[ref]
                        comp = sorted(set(cols) | {ref})
                        fx = [m for m in comp if fcal[m][0] >= ref_acc - X.BUDGET - 1e-9]
                        bf = min(fx, key=lambda m: (fcal[m][1], -fcal[m][0]))
                        ok = [i for i, r in enumerate(cal) if r["acc"] >= ref_acc - X.BUDGET - 1e-9]
                        row = dict(bank=vname, ref=rname, B=b, objective=o, cascade=kind, best_fixed=X.NAMES[bf],
                                   n_settings=len(arms))
                        i = min(ok, key=lambda i: cal[i]["cost"]) if ok else None
                        if i is not None:
                            row.update(best_setting=arms[i][0], best_cal_rel_to_fixed=cal[i]["cost"] / fcal[bf][1],
                                       best_cal_acc=cal[i]["acc"])
                        routed = i is not None and cal[i]["cost"] < fcal[bf][1] - 1e-12
                        row["locked"] = "cascade" if routed else "fallback"
                        if routed:
                            rng = np.random.default_rng(5 + b)
                            per = [ev(arms[i], [bt], ctest, Q["test"], rng) for bt in bt_test]
                            acc = float(np.mean([p["acc"] for p in per]))
                            lifts = [p["acc"] - p["random_acc"] for p in per]
                            tc = float(np.mean([p["cost"] for p in per]))
                            row.update(test_acc=acc, test_escalated=float(np.mean([p["esc"] for p in per])),
                                       random_lift_pp=float(np.mean(lifts)),
                                       random_lift_draw_range=[float(np.percentile(lifts, 2.5)),
                                                               float(np.percentile(lifts, 97.5))])
                        else:
                            row["test_acc"], tc = ftest[bf][0], ftest[bf][1]
                        row.update(test_gap_vs_R101=row["test_acc"] - ftest[X.R101][0],
                                   test_gap_vs_DINO=row["test_acc"] - ftest[X.DINO][0],
                                   saving_vs_ref=100 * (1 - tc / ftest[ref][1]),
                                   saving_vs_best_fixed=100 * (1 - tc / ftest[bf][1]))
                        rows.append(row)
            X.log(event="cascade_cell", bank=vname, B=b)
    X.jdump(X.OUT / "results_cascade.json", dict(meta=dict(cost_note=note, cheap=[X.NAMES[c] for c in CHEAP],
                                                          esc=[X.NAMES[e] for e in ESC]), rows=rows))
    return rows


def report(rows):
    L = ["", "# Baseline: cascades (run a bank model first; not before-inference routing)", "",
         "Per-image cascade: cheap model on the request, the least-confident images rerun as one sub-batch on the "
         "escalation model (both passes charged; sub-batch cost interpolated between A40 table points, an estimate). "
         "Batch rerun: one model per request, uncertain requests rerun whole on the escalation model. Cheap first: "
         "MNv3-L / LCNet-075 / MViT-S; escalation: R101 / DINO-RN50 (whatever the bank holds). Same lock (cal 2k, 1 pp), "
         "test follow-up, random-mix control (same number escalated, at random).", "",
         "Cells: C = cascade lock (test gap vs ref pp / saving vs best fixed %, lift vs random mix pp); "
         "F = fallback to the fixed model named.", ""]
    for ref in X.REFS:
        for o in X.OBJS:
            L += [f"## Cascades, reference {ref}, {o}", "",
                  "| bank | cascade | " + " | ".join(f"B{b}" for b in X.BATCHES) + " |",
                  "|---|---|" + "---|" * len(X.BATCHES)]
            for v in X.VARIANTS:
                for kind in ("image", "batch"):
                    cells = []
                    for b in X.BATCHES:
                        w = [r for r in rows if r["bank"] == v and r["cascade"] == kind and r["B"] == b
                             and r["objective"] == o and r["ref"] == ref]
                        if not w:
                            cells.append("–"); continue
                        w = w[0]
                        g = w["test_gap_vs_R101"] if ref == "R101" else w["test_gap_vs_DINO"]
                        cells.append(f"C {g:+.2f} / {w['saving_vs_best_fixed']:+.1f}%, {w['random_lift_pp']:+.2f}"
                                     if w["locked"] == "cascade" else f"F {w['best_fixed']}")
                    L.append(f"| {v} | {'per-image' if kind == 'image' else 'batch rerun'} | " + " | ".join(cells) + " |")
            L.append("")
    L += ["## Cascade locks (detail)", "",
          "| ref | obj | bank | B | cascade | setting | escalated (test) | test gap vs R101 | vs DINO | saving vs ref % | "
          "saving vs best fixed % | lift vs random pp [draw range] |", "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for w in sorted([r for r in rows if r["locked"] == "cascade"],
                    key=lambda r: (r["ref"], r["objective"], r["bank"], r["B"], r["cascade"])):
        L.append(f"| {w['ref']} | {w['objective']} | {w['bank']} | {w['B']} | {w['cascade']} | {w['best_setting']} | "
                 f"{100 * w['test_escalated']:.0f}% | {w['test_gap_vs_R101']:+.2f} | {w['test_gap_vs_DINO']:+.2f} | "
                 f"{w['saving_vs_ref']:+.1f} | {w['saving_vs_best_fixed']:+.1f} ({w['best_fixed']}) | "
                 f"{w['random_lift_pp']:+.2f} [{w['random_lift_draw_range'][0]:+.2f}, {w['random_lift_draw_range'][1]:+.2f}] |")
    (X.OUT / "report_cascades.md").write_text("\n".join(L) + "\n", encoding="utf-8")


if __name__ == "__main__":
    t = time.time()
    report(run())
    X.log(event="cascades_done", seconds=round(time.time() - t))
