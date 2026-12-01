"""Cluster routers v2, step 1: perfect-membership oracle with classifier-independent groupings, 9-model bank.

Bank (9): the eight 128 px HPC checkpoints (R18, R34, R50, R101, MNv3-S, MNv3-L, EffB0, ShuffleNetV2) plus
MobileViT-S (index 8; logits in artifacts/scratch32_diversity_v1/vit_{dev,test}.npz, same order/roles).
Reference = R101 (best fixed model on router_calibration 2k: 84.45% vs MobileViT-S 83.15%); 1 pp budget vs R101,
fallback to R101.
Costs: PC cost table of strengths_v1 (RTX 2060, FP16); MobileViT-S = ResNet101 entry x PC latency ratio
(artifacts/cluster_routers/no_r101_vit/vit_cost_ratio.json): an ESTIMATE, energy assumed to scale like latency.

Groupings (none uses any bank model's predictions or confusions, except Design B by definition):
  semantic3 / semantic7 / superclass20   hand-made or CIFAR coarse class groups (cluster_v2_groups.py)
  vis-hand-K / vis-r18in-K               image-level k-means (K = 5, 10, 20, 50) on colour/texture statistics or on a
                                         frozen ImageNet ResNet18 (cluster_v2_feats.py); fitted on the fitting fold's
                                         images only, every other image goes to its nearest centroid. Here the
                                         "oracle" is the real router (feature extractor + nearest centroid); its cost
                                         is reported separately.
  B:class / B:stable                     Design B per-model strong classes: acc_m(c) >= acc_R101(c) - delta on the
                                         fitting fold (B:stable additionally on BOTH class-stratified halves of it).
Per group: a model is allowed when its accuracy on that group (fitting fold) is >= R101's - delta; the image goes to
the cheapest allowed model (per image, per-model sub-batches when B > 1), or one model per request = cheapest model
allowed for >= q of the request. Development 8k split into two class-stratified folds (seed 42), fit on one,
evaluate on the other, both directions averaged; calibration 2k as a secondary check. Test set not used.
Baselines at matched share leaving R101: cascade MNv3-L -> R101 (max-softmax), pv-sub2 (ResNet8x2 pairwise head,
in-sample on dev folds), and a same-share random mix (choices shuffled across images / requests).
"""
from __future__ import annotations

import argparse
import json
import pickle
from pathlib import Path

import numpy as np

from pc_tests import cluster_oracle as CO
from pc_tests.cluster_v2_groups import semantic_groups

NAMES = ["R18", "R34", "R50", "R101", "MNv3-S", "MNv3-L", "EffB0", "Shuf", "MViT-S"]
N = len(NAMES)
REF, MNL, VIT = 3, 5, 8
BATCHES = CO.BATCHES
DELTAS = (0.0, 0.02, 0.05)
QS = (0.8, 0.9, 1.0)
VIS_K = (5, 10, 20, 50)
OBJ = CO.OBJ
ROOT = CO.ROOT
ART = ROOT / "artifacts"
OUT = ART / "cluster_routers" / "v2"


# ------------------------------------------------------------------ data

def softmax(L):
    L = L.astype(np.float32)
    p = np.exp(L - L.max(1, keepdims=True))
    return p / p.sum(1, keepdims=True)


def load(a):
    cx = np.load(ART / "cx_pc_v1/dev.npz")
    d = np.load(ART / "strengths_v1/pass/dev.npz")
    v = np.load(ART / "scratch32_diversity_v1/vit_dev.npz")
    labels, role = cx["labels"].astype(int), cx["role"].astype(int)
    assert (v["labels"] == labels).all() and (v["role"] == role).all(), "MobileViT-S order differs"
    pv_ = softmax(v["logits"][0])
    preds = np.concatenate([d["preds"], pv_.argmax(1)[None]], 0)
    confs = np.concatenate([d["confs"].astype(float), pv_.max(1)[None].astype(float)], 0)
    sp = ART / "strengths_v1/pass/dev_scores.npz"
    pv = np.load(sp)["pv"].astype(float) if sp.exists() else None
    t = json.loads((ART / "strengths_v1/cost_table.json").read_text())
    r = json.loads((ART / "cluster_routers/no_r101_vit/vit_cost_ratio.json").read_text())["ratio_interp"]
    t["first"][str(VIT)] = {b: [x * r[b] for x in t["first"][str(REF)][b]] for b in map(str, BATCHES)}
    t["first"][f"fixed{VIT}"] = {b: [x * r[b] for x in t["first"][f"fixed{REF}"][b]] for b in map(str, BATCHES)}
    t["sub"][str(VIT)] = [None] + [[x * r[str(n)] for x in t["sub"][str(REF)][n]] for n in range(1, 129)]
    meta = pickle.load(open(a.cifar_dir / "meta", "rb"), encoding="latin1")
    tr = pickle.load(open(a.cifar_dir / "test", "rb"), encoding="latin1")
    coarse = np.zeros(100, int)
    coarse[np.asarray(tr["fine_labels"])] = np.asarray(tr["coarse_labels"])
    sem = semantic_groups(list(meta["fine_label_names"]))
    sem["superclass20"] = coarse
    f = np.load(OUT / "feats_dev.npz")
    assert (f["labels"] == labels).all()
    feats = {"hand": f["hand"], "r18in": f["r18in"]}
    return labels, role, preds == labels[None], confs, pv, t, sem, feats


# ------------------------------------------------------------------ groupings

def kmeans_groups(X, fit, k, seed=42):
    from sklearn.cluster import KMeans
    from sklearn.decomposition import PCA
    mu, sd = X[fit].mean(0), X[fit].std(0) + 1e-6
    Z = (X - mu) / sd
    if Z.shape[1] > 64:
        p = PCA(64, random_state=seed).fit(Z[fit])
        Z = p.transform(Z)
    km = KMeans(k, n_init=10, random_state=seed).fit(Z[fit])
    return km.predict(Z).astype(int)


def groupings(labels, fit, sem, feats):
    """name -> (group id per image (all images), K, kind)."""
    out = {name: (g[labels], int(g.max()) + 1, "semantic") for name, g in sem.items()}
    for fn, X in feats.items():
        for k in VIS_K:
            out[f"vis-{fn}-{k}"] = (kmeans_groups(X, fit, k), k, "visual")
    out["class"] = (labels.copy(), 100, "class")
    return out


def group_acc(correct, gid, K, idx):
    A = np.full((N, K), np.nan)
    for k in range(K):
        s = idx[gid[idx] == k]
        if len(s):
            A[:, k] = correct[:, s].mean(1)
    return A


def allowed(A, delta):
    g = A >= A[REF][None] - delta - 1e-12
    g[:, np.isnan(A[REF])] = False
    g[REF] = True
    return g


def good_sets(correct, labels, fit, sem, feats, seed=42):
    """name -> (N x K allowed mask, gid per image, info)."""
    res = {}
    h1, h2 = CO.stratified_folds(labels, fit, seed + 1)
    for name, (gid, K, kind) in groupings(labels, fit, sem, feats).items():
        A = group_acc(correct, gid, K, fit)
        for dl in DELTAS:
            g = allowed(A, dl)
            sizes = np.bincount(gid[fit], minlength=K).tolist()
            if name == "class":
                res[f"B:class d={dl}"] = (g, gid, dict(design="B", grouping="per-class", source=kind, delta=dl, K=K))
                gs = g & allowed(group_acc(correct, gid, K, h1), dl) & allowed(group_acc(correct, gid, K, h2), dl)
                gs[REF] = True
                res[f"B:stable d={dl}"] = (gs, gid, dict(design="B", grouping="per-class, both halves", source=kind,
                                                         delta=dl, K=K))
            else:
                res[f"A:{name} d={dl}"] = (g, gid, dict(design="A", grouping=name, source=kind, delta=dl, K=K,
                                                        group_sizes=sizes))
    return res


# ------------------------------------------------------------------ costs and policies

def order_of(table, b, o):
    return [int(j) for j in np.argsort([table["first"][f"fixed{j}"][str(b)][OBJ[o]] for j in range(N)], kind="stable")]


def fixed_cost(table, j, b, o):
    return table["first"][f"fixed{j}"][str(b)][OBJ[o]]


def sub_cost(table, counts, b, o):
    nz = [(m, n) for m, n in enumerate(counts) if n > 0]
    if len(nz) == 1:
        return fixed_cost(table, nz[0][0], b, o)
    return sum(table["sub"][str(m)][n][OBJ[o]] for m, n in nz)


def choose(good, gid, ix, order):
    g = good[:, gid[ix]][order]
    return np.asarray(order)[g.argmax(0)]


def mean_saving(table, choice_of, bts, b, o):
    c = np.mean([sub_cost(table, np.bincount(choice_of(ix), minlength=N), b, o) for bt in bts for ix in bt])
    return 100 * (1 - c / fixed_cost(table, REF, b, o))


def cascade_matched(correct, confs, pv, fit, ev, s, table, bts):
    if s <= 0:
        return None
    out = {}
    arms = [("cascade", confs[MNL])] + ([] if pv is None else [("pv-sub2", pv[:, MNL] - pv[:, REF])])
    for name, score in arms:
        t = float(np.quantile(score[fit], 1 - s))
        stay = score >= t
        ch = np.where(stay, MNL, REF)
        row = dict(gap_pp=100 * float(correct[ch[ev], ev].mean() - correct[REF, ev].mean()),
                   leave_share=100 * float(stay[ev].mean()), saving={})
        for b in BATCHES:
            for o in OBJ:
                k = OBJ[o]
                if name == "cascade":
                    cs = [table["first"][str(MNL)][str(b)][k] + (table["sub"][str(REF)][int((~stay[ix]).sum())][k]
                                                                 if (~stay[ix]).any() else 0) for bt in bts[b] for ix in bt]
                    row["saving"][f"B{b}_{o}"] = 100 * (1 - np.mean(cs) / fixed_cost(table, REF, b, o))
                else:
                    row["saving"][f"B{b}_{o}"] = mean_saving(table, lambda ix: ch[ix], bts[b], b, o)
        out[name] = row
    return out


def run_split(tag, correct, labels, confs, pv, table, sem, feats, fit, ev, a):
    sets = good_sets(correct, labels, fit, sem, feats, a.seed)
    r101 = 100 * float(correct[REF, ev].mean())
    bts = {b: CO.streams(ev, b, a.seed, a.draws) for b in BATCHES}
    rows = []
    for name, (good, gid, info) in sets.items():
        for o in OBJ:
            full = np.full(len(labels), REF)
            row = dict(split=tag, policy=name, kind="per-image", objective=o, **info,
                       allowed_groups={NAMES[j]: int(good[j].sum()) for j in range(N) if j != REF}, saving={})
            for b in BATCHES:
                full[ev] = choose(good, gid, ev, order_of(table, b, o))
                if b == 1:
                    ch = full[ev].copy()
                    acc = 100 * float(correct[ch, ev].mean())
                    rnd = np.random.default_rng(a.seed + 11).permutation(ch)
                    row.update(acc=acc, gap_pp=acc - r101, gap_ci=CO.boot_gap(correct, ch, ev, a.boot),
                               random_mix_gap_pp=100 * float(correct[rnd, ev].mean()) - r101,
                               leave_share=100 * float((ch != REF).mean()),
                               model_share={NAMES[j]: round(100 * float((ch == j).mean()), 2)
                                            for j in range(N) if (ch == j).any()})
                row["saving"][str(b)] = mean_saving(table, lambda ix, f=full.copy(): f[ix], bts[b], b, o)
            row["matched"] = cascade_matched(correct, confs, pv, fit, ev, row["leave_share"] / 100, table, bts)
            rows.append(row)
        for q in QS:
            for o in OBJ:
                row = dict(split=tag, policy=name, kind=f"per-batch q={q}", objective=o, q=q, **info, by_b={})
                for b in BATCHES[1:]:
                    order = order_of(table, b, o)
                    accs, refs, rnds, costs, chs = [], [], [], [], []
                    for di, bt in enumerate(bts[b]):
                        cov = good[:, gid[bt]].mean(2)
                        ch = np.asarray(order)[(cov[order] >= q - 1e-12).argmax(0)]
                        accs.append(correct[ch[:, None], bt].mean()); refs.append(correct[REF, bt].mean())
                        chr_ = np.random.default_rng([a.seed + 7, b, di]).permutation(ch)
                        rnds.append(correct[chr_[:, None], bt].mean())
                        costs.append(np.mean([fixed_cost(table, m, b, o) for m in ch])); chs.append(ch)
                    chs = np.concatenate(chs)
                    row["by_b"][str(b)] = dict(gap_pp=100 * (np.mean(accs) - np.mean(refs)),
                                               random_mix_gap_pp=100 * (np.mean(rnds) - np.mean(refs)),
                                               leave_share=100 * float((chs != REF).mean()),
                                               saving=100 * (1 - np.mean(costs) / fixed_cost(table, REF, b, o)))
                rows.append(row)
    return dict(split=tag, r101_acc=r101, fixed_acc={NAMES[j]: 100 * float(correct[j, ev].mean()) for j in range(N)},
                rows=rows)


# ------------------------------------------------------------------ report

def merge(ra, rb):
    out = []
    for x, y in zip(ra["rows"], rb["rows"]):
        assert (x["policy"], x["kind"], x["objective"]) == (y["policy"], y["kind"], y["objective"])
        m = {k: x[k] for k in ("policy", "kind", "objective", "design", "grouping", "delta")}
        if x["kind"] == "per-image":
            for k in ("gap_pp", "random_mix_gap_pp", "leave_share"):
                m[k] = (x[k] + y[k]) / 2
            m["gap_folds"] = [x["gap_pp"], y["gap_pp"]]
            m["saving"] = {b: (x["saving"][b] + y["saving"][b]) / 2 for b in x["saving"]}
            ms = {}
            for r in (x, y):
                for k, v in r["model_share"].items():
                    ms[k] = ms.get(k, 0) + v / 2
            m["model_share"] = ms
            m["matched"] = None if not (x["matched"] and y["matched"]) else {
                n: dict(gap_pp=(x["matched"][n]["gap_pp"] + y["matched"][n]["gap_pp"]) / 2,
                        saving={k: (x["matched"][n]["saving"][k] + y["matched"][n]["saving"][k]) / 2
                                for k in x["matched"][n]["saving"]}) for n in x["matched"]}
        else:
            m["by_b"] = {b: {k: (x["by_b"][b][k] + y["by_b"][b][k]) / 2 for k in x["by_b"][b]} for b in x["by_b"]}
        out.append(m)
    return out


def markdown(res, merged, cal):
    f = CO.fmt
    L = ["# Cluster routers v2, step 1: perfect-membership oracle (9 models, classifier-independent groupings)", "",
         "Development screening, test set not used. See the script docstring for the protocol. R101 on the evaluation "
         f"halves {res['a']['r101_acc']:.2f}% / {res['b']['r101_acc']:.2f}%, calibration {cal['r101_acc']:.2f}%. "
         "MobileViT-S costs are ESTIMATES (R101 cost x PC latency ratio). Savings are PC cost-table predictions without "
         "router cost (for vis-* the feature extractor would be the router).", ""]
    for o in OBJ:
        L += [f"## Per image ({o} cost order), both fold directions averaged", "",
              "| policy | gap vs R101 (fold a / b) | random mix @ same choices | leaving R101 | models receiving | "
              "saving B1 / B8 / B32 / B128 | cascade @ matched: gap, saving B1 / B8 / B128 | pv-sub2 @ matched: gap |",
              "|---|---|---|---|---|---|---|---|"]
        for m in merged:
            if m["kind"] != "per-image" or m["objective"] != o:
                continue
            ms = ", ".join(f"{k} {v:.0f}%" for k, v in sorted(m["model_share"].items(), key=lambda kv: -kv[1])
                           if k != "R101" and v >= 1) or "-"
            mt = m["matched"]
            cs = "-" if not mt else f"{mt['cascade']['gap_pp']:+.2f} pp, " + " / ".join(
                f(mt["cascade"]["saving"][f"B{b}_{o}"]) for b in (1, 8, 128)) + "%"
            ps = "-" if not mt or "pv-sub2" not in mt else f"{mt['pv-sub2']['gap_pp']:+.2f} pp"
            L.append(f"| {m['policy']} | {m['gap_pp']:+.2f} ({m['gap_folds'][0]:+.2f} / {m['gap_folds'][1]:+.2f}) | "
                     f"{m['random_mix_gap_pp']:+.2f} | {m['leave_share']:.1f}% | {ms} | "
                     + " / ".join(f(m["saving"][str(b)]) for b in (1, 8, 32, 128)) + f"% | {cs} | {ps} |")
        L.append("")
    for o in OBJ:
        L += [f"## One model per request ({o} cost order)", "",
              "Cells: gap vs R101 / random-mix gap / requests leaving R101 / predicted saving. 'R101' = under 0.5% leave.",
              "", "| policy | q | B8 | B16 | B32 | B64 | B128 |", "|---|---|---|---|---|---|---|"]
        for m in merged:
            if not m["kind"].startswith("per-batch") or m["objective"] != o:
                continue
            if all(d["leave_share"] < 1 for d in m["by_b"].values()):
                continue
            cell = lambda d: "R101" if d["leave_share"] < 0.5 else \
                f"{d['gap_pp']:+.2f} / {d['random_mix_gap_pp']:+.2f} / {d['leave_share']:.0f}% / {d['saving']:+.0f}%"
            L.append(f"| {m['policy']} | {m['kind'].split('=')[1]} | " + " | ".join(cell(d) for d in m["by_b"].values()) + " |")
        L += ["", "Rows where under 1% leave R101 at every B are omitted (see JSON).", ""]
    L += ["## Calibration 2k check (fitted on all development 8k)", "",
          "| policy | objective | gap vs R101 [95% CI] | random mix | leaving R101 | saving B1 / B8 / B128 | cascade @ matched: gap |",
          "|---|---|---|---|---|---|---|"]
    for r in cal["rows"]:
        if r["kind"] != "per-image":
            continue
        mt = r["matched"]
        L.append(f"| {r['policy']} | {r['objective']} | {r['gap_pp']:+.2f} [{r['gap_ci'][0]:+.2f}, {r['gap_ci'][1]:+.2f}] | "
                 f"{r['random_mix_gap_pp']:+.2f} | {r['leave_share']:.1f}% | "
                 + " / ".join(f(r["saving"][str(b)]) for b in (1, 8, 128)) + "% | "
                 + ("-" if not mt else f"{mt['cascade']['gap_pp']:+.2f} pp") + " |")
    return "\n".join(L)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cifar-dir", type=Path, default=ROOT.parent / "brand_new_pearl/data/cifar-100-python")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--draws", type=int, default=20)
    ap.add_argument("--boot", type=int, default=1000)
    a = ap.parse_args()
    labels, role, correct, confs, pv, table, sem, feats = load(a)
    dev, cal = np.flatnonzero(role == 0), np.flatnonzero(role == 1)
    f1, f2 = CO.stratified_folds(labels, dev, a.seed)
    res = {"a": run_split("fit fold1 -> eval fold2", correct, labels, confs, pv, table, sem, feats, f1, f2, a),
           "b": run_split("fit fold2 -> eval fold1", correct, labels, confs, pv, table, sem, feats, f2, f1, a)}
    calres = run_split("fit dev8k -> eval calibration2k", correct, labels, confs, pv, table, sem, feats, dev, cal, a)
    merged = merge(res["a"], res["b"])
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "oracle.json").write_text(json.dumps(dict(note=__doc__, folds=res, merged=merged, calibration=calres,
                                                     test_used=False), indent=1, default=float))
    (OUT / "oracle.md").write_text(markdown(res, merged, calres), encoding="utf-8")
    print("wrote", OUT / "oracle.md")


if __name__ == "__main__":
    main()
