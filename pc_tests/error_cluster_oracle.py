"""Error-based clusters, step 1: perfect-membership ORACLE (upper bound) on the 9-model bank (main) and 8-model bank.

Images (not classes) are grouped by WHICH CLASSIFIERS GOT THEM RIGHT. Clusters are fitted on the fitting dev half only;
evaluation-half images are put in a cluster with their own TRUE correctness / true-class-probability vector (nearest
fitting-half centroid, or exact pattern). That uses the answers, so every number here is an UPPER BOUND, not a router.

Feature spaces (bank models only; 8-model bank = indices 0..7, MobileViT-S never allowed):
  bin     correct/incorrect bit per model           k-means K 5/8/12/20; agglomerative (average linkage) on Hamming
                                                    and on Jaccard distance, same K; exact pattern (patterns with
                                                    >= 20 fitting images are groups, the rest go to the nearest one)
  soft    true-class softmax probability per model, standardized on the fitting half, k-means K 5/8/12/20
  rel     per model != R101: right-where-R101-wrong and wrong-where-R101-right bits, k-means K 5/8/12/20
  LABEL-FREE (inference-available, but needs EVERY bank model run on the image first):
  lf-conf max-softmax confidence per model, standardized, k-means K 5/8/12/20
  lf-agree bit per model != R101: same argmax as R101, k-means K 5/8/12/20
Per cluster, per model accuracy on the fitting half; allowed = >= R101 - delta (delta 0/0.02/0.05); per image the
cheapest allowed model (per-model sub-batches when B > 1), or one model per request (cheapest model allowed for >= q of
the request, q 0.8/0.9/1.0). Policy/cost machinery = cluster_v2_oracle.run_split (PC cost table, MobileViT-S cost
ESTIMATED as R101 x PC latency ratio). Dev 8k two class-stratified folds (seed 42), both directions averaged;
calibration 2k (fit on dev 8k) as a check. Test not used. Comparisons at matched share leaving R101: MNv3-L -> R101
per-image cascade, one-model-per-request cascade with batch rerun (cluster_oracle.batch_rerun), random mix of the
same choices. Savings exclude router cost (oracle; label-free variants would pay for all bank models, see md).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from pc_tests import cluster_oracle as CO
from pc_tests import cluster_v2_oracle as V2

ART = V2.ART
OUT = ART / "cluster_routers" / "error_clusters"
KS = (5, 8, 12, 20)
MIN_PAT = 20
NAMES, REF, MNL, VIT = V2.NAMES, V2.REF, V2.MNL, V2.VIT


def true_probs(labels):
    cx = np.load(ART / "cx_pc_v1/dev.npz")
    v = np.load(ART / "scratch32_diversity_v1/vit_dev.npz")
    out = []
    for L in list(cx["logits"]) + [v["logits"][0]]:
        p = V2.softmax(L)
        out.append(p[np.arange(len(labels)), labels])
    return np.stack(out)


# ------------------------------------------------------------------ clusterings

def std(X, fit):
    mu, sd = X[fit].mean(0), X[fit].std(0) + 1e-6
    return (X - mu) / sd


def km(Z, fit, k, seed=42):
    from sklearn.cluster import KMeans
    return KMeans(k, n_init=10, random_state=seed).fit(Z[fit]).predict(Z).astype(int)


def agglo(B, fit, k, metric):
    from sklearn.cluster import AgglomerativeClustering
    from scipy.spatial.distance import cdist
    Bf = B[fit].astype(bool)
    lab = AgglomerativeClustering(n_clusters=k, metric=metric, linkage="average").fit_predict(Bf)
    cen = np.stack([B[fit][lab == c].mean(0) for c in range(k)])
    if metric == "hamming":
        d = cdist(B.astype(float), cen, "cityblock")
    else:  # generalized Jaccard distance to the soft centroid
        Bx = B.astype(float)
        mn = np.minimum(Bx[:, None], cen[None]).sum(2)
        mx = np.maximum(Bx[:, None], cen[None]).sum(2)
        d = 1 - np.where(mx > 0, mn / np.maximum(mx, 1e-12), 1.0)
    g = d.argmin(1)
    g[fit] = lab
    return g


def exact_pattern(B, fit):
    keys = B.astype(int) @ (1 << np.arange(B.shape[1]))
    u, c = np.unique(keys[fit], return_counts=True)
    keep = u[c >= MIN_PAT]
    pats = ((keep[:, None] >> np.arange(B.shape[1])) & 1)
    pos = {k: i for i, k in enumerate(keep)}
    cnt = c[c >= MIN_PAT]
    g = np.empty(len(keys), int)
    for i, k in enumerate(keys):
        if k in pos:
            g[i] = pos[k]
        else:
            d = np.abs(pats - B[i].astype(int)).sum(1)
            best = np.flatnonzero(d == d.min())
            g[i] = best[np.argmax(cnt[best])]
    return g, len(keep)


def groupings(bank, correct, tprob, confs, fit):
    B = correct[bank].T.astype(np.int8)
    oth = [m for m in bank if m != REF]
    rel = np.concatenate([(correct[oth] & ~correct[REF][None]).T, (~correct[oth] & correct[REF][None]).T], 1)
    preds_agree = None
    out = {}
    Zs = std(tprob[bank].T, fit)
    Zc = std(confs[bank].T, fit)
    for k in KS:
        out[f"bin-km-{k}"] = (km(B.astype(float), fit, k), k, "oracle")
        out[f"bin-hamming-{k}"] = (agglo(B, fit, k, "hamming"), k, "oracle")
        out[f"bin-jaccard-{k}"] = (agglo(B, fit, k, "jaccard"), k, "oracle")
        out[f"soft-km-{k}"] = (km(Zs, fit, k), k, "oracle")
        out[f"rel-km-{k}"] = (km(rel.astype(float), fit, k), k, "oracle")
        out[f"lf-conf-{k}"] = (km(Zc, fit, k), k, "label-free")
    g, K = exact_pattern(B, fit)
    out[f"bin-pattern"] = (g, K, "oracle")
    return out


AGREE = {}


def make_good_sets(bank, tprob, confs, preds):
    def good_sets(correct, labels, fit, sem, feats, seed=42):
        gr = groupings(bank, correct, tprob, confs, fit)
        oth = [m for m in bank if m != REF]
        A_ = (preds[oth] == preds[REF][None]).T.astype(float)
        for k in KS:
            gr[f"lf-agree-{k}"] = (km(A_, fit, k), k, "label-free")
        res = {}
        for name, (gid, K, kind) in gr.items():
            A = V2.group_acc(correct, gid, K, fit)
            for dl in V2.DELTAS:
                g = V2.allowed(A, dl)
                if VIT not in bank:
                    g[VIT] = False
                res[f"{name} d={dl}"] = (g, gid, dict(design="E", grouping=name, source=kind, delta=dl, K=K,
                                                      group_sizes=np.bincount(gid[fit], minlength=K).tolist()))
        return res
    return good_sets


def add_rerun(out, correct, confs, table, fit, ev, a):
    bts = {b: CO.streams(ev, b, a.seed, a.draws) for b in V2.BATCHES}
    for r in out["rows"]:
        if not r["kind"].startswith("per-batch"):
            continue
        for b, d in r["by_b"].items():
            s = d["leave_share"] / 100
            if s <= 0.005:
                d.update(rerun_gap_pp=np.nan, rerun_saving=np.nan, rerun_leave=0.0)
                continue
            rr = CO.batch_rerun(correct, confs, fit, bts[int(b)], int(b), r["objective"], min(s, 0.999), table, a)
            d.update(rerun_gap_pp=rr["gap_pp"], rerun_saving=rr["saving"], rerun_leave=rr["leave_share"])
    return out


# ------------------------------------------------------------------ decision + report

def beats(r, o):
    """per-image row r: inside 1 pp budget and saving > matched per-image cascade at B1 and B128 (same objective)."""
    if r["kind"] != "per-image" or r["objective"] != o or not r["matched"] or r["gap_pp"] < -1.0:
        return False
    c = r["matched"]["cascade"]["saving"]
    return all(r["saving"][str(b)] > c[f"B{b}_{o}"] for b in (1, 128)) and \
        r["gap_pp"] >= r["matched"]["cascade"]["gap_pp"] - 1.0


def beats_batch(r, b):
    d = r["by_b"][str(b)]
    return d["leave_share"] > 0.5 and d["gap_pp"] >= -1.0 and not np.isnan(d["rerun_saving"]) and \
        d["saving"] > d["rerun_saving"]


def decide(res, cal):
    wins = []
    for ra, rb, rc in zip(res["a"]["rows"], res["b"]["rows"], cal["rows"]):
        assert ra["policy"] == rb["policy"] == rc["policy"] and ra["kind"] == rc["kind"]
        if ra["kind"] == "per-image":
            if all(beats(r, ra["objective"]) for r in (ra, rb, rc)):
                wins.append((ra["policy"], "per-image", ra["objective"], "B1+B128"))
        else:
            for b in ra["by_b"]:
                if all(beats_batch(r, b) for r in (ra, rb, rc)):
                    wins.append((ra["policy"], ra["kind"], ra["objective"], f"B{b}"))
    return wins


def report(bank_tag, res, merged, cal, wins, lf_cost):
    f = CO.fmt
    L = [f"## {bank_tag}", "",
         f"R101 on evaluation halves {res['a']['r101_acc']:.2f}% / {res['b']['r101_acc']:.2f}%, calibration "
         f"{cal['r101_acc']:.2f}%. Decision: {len(wins)} (policy, mode, objective, B) settings beat the matched "
         "cascade on fold a, fold b AND calibration (within 1 pp of R101)"
         + (": " + "; ".join(f"{w[0]} {w[1]} {w[2]} {w[3]}" for w in wins[:12]) + (" ..." if len(wins) > 12 else "")
            if wins else "."), ""]
    for o in CO.OBJ:
        L += [f"### Per image, {o} cost order (dev folds averaged; oracle membership; no router cost)", "",
              "| policy | gap vs R101 (a / b) | random mix | leaving R101 | models | saving B1 / B8 / B32 / B128 | "
              "per-image cascade @ matched: gap, saving B1 / B8 / B128 | calib gap / saving B1 / B128 |",
              "|---|---|---|---|---|---|---|---|"]
        calrows = {(r["policy"], r["objective"]): r for r in cal["rows"] if r["kind"] == "per-image"}
        for m in merged:
            if m["kind"] != "per-image" or m["objective"] != o or m["delta"] == 0.05:
                continue
            ms = ", ".join(f"{k} {v:.0f}%" for k, v in sorted(m["model_share"].items(), key=lambda kv: -kv[1])
                           if k != "R101" and v >= 2) or "-"
            mt = m["matched"]
            cs = "-" if not mt else f"{mt['cascade']['gap_pp']:+.2f}, " + " / ".join(
                f(mt["cascade"]["saving"][f"B{b}_{o}"]) for b in (1, 8, 128)) + "%"
            c = calrows[(m["policy"], o)]
            L.append(f"| {m['policy']} | {m['gap_pp']:+.2f} ({m['gap_folds'][0]:+.2f} / {m['gap_folds'][1]:+.2f}) | "
                     f"{m['random_mix_gap_pp']:+.2f} | {m['leave_share']:.1f}% | {ms} | "
                     + " / ".join(f(m["saving"][str(b)]) for b in (1, 8, 32, 128)) + f"% | {cs} | "
                     f"{c['gap_pp']:+.2f} / {f(c['saving']['1'])} / {f(c['saving']['128'])}% |")
        L += ["", "delta = 0.05 rows omitted here (all far outside the budget; see JSON).", ""]
    L += ["### One model per request, latency (dev folds averaged)", "",
          "Cells: gap / leaving R101 / saving | one-per-request rerun cascade @ matched: gap / saving. q = 0.9 only "
          "(0.8 / 1.0 in JSON).", "", "| policy | B8 | B32 | B128 |", "|---|---|---|---|"]
    for m in merged:
        if m["kind"] != "per-batch q=0.9" or m["objective"] != "latency" or m["delta"] == 0.05:
            continue
        cell = lambda d: "R101" if d["leave_share"] < 0.5 else (
            f"{d['gap_pp']:+.2f} / {d['leave_share']:.0f}% / {d['saving']:+.0f}% | "
            f"{d['rerun_gap_pp']:+.2f} / {d['rerun_saving']:+.0f}%")
        L.append(f"| {m['policy']} | " + " | ".join(cell(m["by_b"][b]) for b in ("8", "32", "128")) + " |")
    L += ["", f"Label-free variants (lf-*) need every bank model's output before routing: running all of them costs "
          + ", ".join(f"B{b} {v:.2f}x" for b, v in lf_cost.items()) + " of fixed R101 latency (PC table), so any "
          "lf-* saving above is unreachable in practice.", ""]
    return "\n".join(L)


def run_bank(tag, bank, labels, role, correct, confs, pv, table, sem, feats, tprob, preds, a):
    V2.good_sets = make_good_sets(bank, tprob, confs, preds)
    dev, cal = np.flatnonzero(role == 0), np.flatnonzero(role == 1)
    f1, f2 = CO.stratified_folds(labels, dev, a.seed)
    args = (correct, labels, confs, pv, table, sem, feats)
    res = {"a": add_rerun(V2.run_split("fit fold1 -> eval fold2", *args, f1, f2, a), correct, confs, table, f1, f2, a),
           "b": add_rerun(V2.run_split("fit fold2 -> eval fold1", *args, f2, f1, a), correct, confs, table, f2, f1, a)}
    calres = add_rerun(V2.run_split("fit dev8k -> eval calibration2k", *args, dev, cal, a), correct, confs, table,
                       dev, cal, a)
    merged = V2.merge(res["a"], res["b"])
    for x, y, m in zip(res["a"]["rows"], res["b"]["rows"], merged):
        if m["kind"].startswith("per-batch"):
            for b in m["by_b"]:
                for k in ("rerun_gap_pp", "rerun_saving", "rerun_leave"):
                    m["by_b"][b][k] = (x["by_b"][b][k] + y["by_b"][b][k]) / 2
    wins = decide(res, calres)
    lf_cost = {b: sum(V2.fixed_cost(table, j, b, "latency") for j in bank) / V2.fixed_cost(table, REF, b, "latency")
               for b in (1, 8, 128)}
    return dict(folds=res, merged=merged, calibration=calres, wins=wins, lf_cost=lf_cost), \
        report(tag, res, merged, calres, wins, lf_cost)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cifar-dir", type=Path, default=V2.ROOT.parent / "brand_new_pearl/data/cifar-100-python")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--draws", type=int, default=20)
    ap.add_argument("--boot", type=int, default=1000)
    ap.add_argument("--banks", nargs="+", default=["9", "8"])
    a = ap.parse_args()
    labels, role, correct, confs, pv, table, sem, feats = V2.load(a)
    tprob = true_probs(labels)
    d = np.load(ART / "strengths_v1/pass/dev.npz")
    v = np.load(ART / "scratch32_diversity_v1/vit_dev.npz")
    preds = np.concatenate([d["preds"], V2.softmax(v["logits"][0]).argmax(1)[None]], 0)
    assert ((preds == labels[None]) == correct).all()
    OUT.mkdir(parents=True, exist_ok=True)
    js, md = {}, []
    for bk in a.banks:
        bank = list(range(9)) if bk == "9" else list(range(8))
        tag = "9-model bank (8 HPC + MobileViT-S, MAIN)" if bk == "9" else "8-model HPC bank (secondary)"
        js[bk], m = run_bank(tag, bank, labels, role, correct, confs, pv, table, sem, feats, tprob, preds, a)
        md.append(m)
        print(tag, "wins:", len(js[bk]["wins"]), js[bk]["wins"][:20], flush=True)
    (OUT / "oracle_raw.json").write_text(json.dumps(dict(note=__doc__, banks=js, test_used=False), indent=1,
                                                    default=lambda x: None if isinstance(x, float) and np.isnan(x)
                                                    else float(x)))
    (OUT / "oracle_body.md").write_text("\n".join(md), encoding="utf-8")
    print("wrote", OUT)


if __name__ == "__main__":
    main()
