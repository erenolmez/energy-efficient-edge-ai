"""Cluster routers, step 1: oracle / perfect-membership kill test (offline, PC cost model, no training, no GPU).

Question: if a router knew each image's TRUE class (Design B: per-model "good class" sets) or TRUE cluster (Design A:
class clusterings with a per-cluster accuracy table), how much could it move off ResNet101 while staying within the
1 pp budget, and what would the PC cost model predict? If even this upper bound is weak, the cluster routers are dead.

Data: saved per-image predictions of the eight 128-px HPC checkpoints (artifacts/strengths_v1/pass/dev.npz, same
order as artifacts/cx_pc_v1/dev.npz which carries labels and roles). Development 8k (role 0) is split into two folds,
stratified by class (seed 42); tables are fitted on one fold and evaluated on the other, then the folds are swapped.
Calibration 2k (role 1) is used only as a secondary evaluation with tables fitted on all of development 8k. The test
set is not touched.

Policies (true class -> membership):
  per-image   cheapest model (cost order of this B and objective) whose good set contains the image, else R101.
              B = 1: one call per image; B > 1: per-model sub-batches.
  per-batch   one model per request: cheapest model whose good set covers >= q of the request, else R101.
Costs: PC cost table of strengths_v1 (RTX 2060, FP16): fixed model on a request = first["fixed<j>"][B]; per-model
sub-batches = sum sub[m][n_m] (a single group is costed as the fixed model). "+router" adds the ResNet8x2 router
(first["r8w2"][B]) as a stand-in for a cheap membership predictor, with sub-calls after it.
Baselines at matched share of images leaving R101 (threshold set on the fitting fold):
  cascade     MNv3-L on everything, max-softmax below the threshold -> R101 (as in pc_full_pipeline).
  pv-sub2     ResNet8x2 pairwise head (strengths_v1 "pv" scores), per image MNv3-L if P(MNv3-L)-P(R101) >= -margin,
              else R101, sub-batches. NOTE: this head was trained on all of development 8k, so on dev folds it is
              in-sample (optimistic); on calibration 2k it is out-of-sample.
Reported: accuracy, accuracy gap vs R101, share leaving R101, which models receive images, predicted latency and
energy saving vs fixed R101. Nothing here is locked; this is development screening.
"""
from __future__ import annotations

import argparse
import json
import pickle
from pathlib import Path

import numpy as np

NAMES = ["R18", "R34", "R50", "R101", "MNv3-S", "MNv3-L", "EffB0", "Shuf"]
REF, MNL = 3, 5
BATCHES = (1, 8, 16, 32, 64, 128)
DELTAS = (0.0, 0.02, 0.05)
QS = (0.8, 0.9, 1.0)
KS = (5, 10, 20)
OBJ = {"latency": 0, "energy": 1}
ROOT = Path(__file__).resolve().parents[1]


# ------------------------------------------------------------------ data

def load(args):
    a = np.load(args.cx_dev)
    d = np.load(args.pass_dev)
    labels, role = a["labels"].astype(int), a["role"].astype(int)
    preds = d["preds"]
    assert (a["logits"][:, :256].astype(np.float32).argmax(2) == preds[:, :256]).all(), "saved files not aligned"
    sp = args.pass_dev.with_name("dev_scores.npz")
    pv = np.load(sp)["pv"].astype(float) if sp.exists() else None      # None: no pairwise baseline for this bank
    table = json.loads(args.cost.read_text())
    t = pickle.load(open(args.cifar_meta, "rb"), encoding="latin1")     # fine -> coarse mapping (labels only)
    coarse = np.zeros(100, int)
    coarse[np.asarray(t["fine_labels"])] = np.asarray(t["coarse_labels"])
    return labels, role, preds == labels[None], d["confs"].astype(float), pv, table, coarse, preds


def stratified_folds(labels, idx, seed=42):
    rng = np.random.default_rng(seed)
    f1 = []
    for c in range(100):
        ic = rng.permutation(idx[labels[idx] == c])
        f1.append(ic[: len(ic) // 2])
    f1 = np.sort(np.concatenate(f1))
    return f1, np.setdiff1d(idx, f1)


# ------------------------------------------------------------------ good sets

def class_acc(correct, labels, idx):
    A = np.zeros((8, 100))
    for c in range(100):
        s = idx[labels[idx] == c]
        A[:, c] = correct[:, s].mean(1)
    return A


def confusion(preds_ref, labels, idx):
    M = np.zeros((100, 100))
    np.add.at(M, (labels[idx], preds_ref[idx]), 1)
    return M / M.sum(1, keepdims=True)


def clusterings(A, conf, coarse, seed=42):
    from sklearn.cluster import KMeans, SpectralClustering, AgglomerativeClustering
    out = {"superclass20": coarse.copy()}
    for k in KS:
        out[f"kmeans-acc{k}"] = KMeans(k, n_init=20, random_state=seed).fit_predict(A.T)
    W = (conf + conf.T) / 2
    np.fill_diagonal(W, 0)
    W = W + 1e-4                                        # keep the graph connected
    for k in KS:
        out[f"spectral-conf{k}"] = SpectralClustering(k, affinity="precomputed", random_state=seed,
                                                       assign_labels="discretize").fit_predict(W)
        D = 1 - W / W.max()
        np.fill_diagonal(D, 0)
        out[f"agglo-conf{k}"] = AgglomerativeClustering(k, metric="precomputed", linkage="average").fit_predict(D)
    return out


def good_sets(correct, labels, fit, preds, coarse):
    """name -> (8 x 100 bool good mask, info)."""
    A = class_acc(correct, labels, fit)
    res = {}
    for dl in DELTAS:
        g = A >= A[REF][None] - dl - 1e-12
        g[REF] = True
        res[f"B:class delta={dl}"] = (g, dict(design="B", clustering="per-class", delta=dl))
    cl = clusterings(A, confusion(preds[REF], labels, fit), coarse)
    for name, lab in cl.items():
        K = int(lab.max()) + 1
        cy = lab[labels[fit]]
        AC = np.stack([correct[:, fit][:, cy == k].mean(1) for k in range(K)], 1)   # 8 x K, image-weighted
        for dl in DELTAS:
            gk = AC >= AC[REF][None] - dl - 1e-12
            g = gk[:, lab]
            g[REF] = True
            res[f"A:{name} delta={dl}"] = (g, dict(design="A", clustering=name, delta=dl, K=K,
                                                     cluster_sizes=np.bincount(lab, minlength=K).tolist()))
    return res


# ------------------------------------------------------------------ costs

def order_of(table, b, o):
    return [int(j) for j in np.argsort([table["first"][f"fixed{j}"][str(b)][OBJ[o]] for j in range(8)], kind="stable")]


def fixed_cost(table, j, b, o):
    return table["first"][f"fixed{j}"][str(b)][OBJ[o]]


def subbatch_cost(table, counts, b, o, router=None):
    k = OBJ[o]
    nz = [(m, n) for m, n in enumerate(counts) if n > 0]
    if router is None:
        if len(nz) == 1:
            return fixed_cost(table, nz[0][0], b, o)
        return sum(table["sub"][str(m)][n][k] for m, n in nz)
    return table["first"][router][str(b)][k] + sum(table["sub"][str(m)][n][k] for m, n in nz)


def streams(idx, b, seed, draws):
    out = []
    for d in range(1 if b == 1 else draws):
        p = np.random.default_rng([seed, b, d]).permutation(idx)
        k = len(p) // b
        out.append(p[: k * b].reshape(k, b))
    return out


# ------------------------------------------------------------------ policies

def per_image_choice(good, labels, ev, order):
    g = good[:, labels[ev]][order]                     # 8 (in cost order) x n
    return np.asarray(order)[g.argmax(0)]             # R101 is always good, so argmax finds a True


def boot_gap(correct, choice, ev, nboot, seed=0):
    rng = np.random.default_rng(seed)
    got = correct[choice, ev].astype(float)
    d = got - correct[REF, ev]
    bs = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(nboot)]
    return [100 * float(np.percentile(bs, 2.5)), 100 * float(np.percentile(bs, 97.5))]


def eval_cost(table, assign_fn, bts, b, o, R101c, router=None):
    """assign_fn(batch idx) -> model per image. Mean cost per request over draws; saving vs fixed R101."""
    tot, n = 0.0, 0
    for bt in bts:
        for ix in bt:
            m = assign_fn(ix)
            tot += subbatch_cost(table, np.bincount(m, minlength=8), b, o, router)
            n += 1
    c = tot / n
    return 100 * (1 - c / R101c)


def share_dict(choice):
    return {NAMES[j]: round(100 * float((choice == j).mean()), 2) for j in range(8) if (choice == j).any()}


def baselines(correct, confs, pv, fit, ev, s, table, bts_by_b):
    """Cascade MNv3-L->R101 and pv-sub2 at share s of images leaving R101 (thresholds from the fit fold)."""
    out = {}
    if s <= 0:
        return None
    arms = [("cascade", confs[MNL], None)] + ([] if pv is None else [("pv-sub2", pv[:, MNL] - pv[:, REF], "pv")])
    for name, score, router in arms:
        t = float(np.quantile(score[fit], 1 - s))      # top-s scores stay on MNv3-L
        stay = score >= t
        choice = np.where(stay, MNL, REF)
        acc = 100 * float(correct[choice[ev], ev].mean())
        row = dict(threshold=t, leave_share=100 * float(stay[ev].mean()), acc=acc,
                   gap_pp=acc - 100 * float(correct[REF, ev].mean()), saving={})
        for b in BATCHES:
            for o in OBJ:
                R101c = fixed_cost(table, REF, b, o)
                tot, n = 0.0, 0
                k = OBJ[o]
                for bt in bts_by_b[b]:
                    for ix in bt:
                        ne = int((~stay[ix]).sum())
                        if name == "cascade":    # MNv3-L on the whole request, R101 on the escalated sub-batch
                            c = table["first"][str(MNL)][str(b)][k] + (table["sub"][str(REF)][ne][k] if ne else 0)
                        else:
                            c = subbatch_cost(table, np.bincount(choice[ix], minlength=8), b, o, router)
                        tot += c; n += 1
                row["saving"][f"B{b}_{o}"] = 100 * (1 - tot / n / R101c)
        out[name] = row
    return out


def batch_rerun(correct, confs, fit, bts_ev, b, o, s, table, args):
    """One-model-per-request baseline at share s of requests kept off R101: MNv3-L on the whole request, rerun the
    whole request on R101 when its mean MNv3-L max-softmax is below a threshold (quantile on fit-fold requests)."""
    fb = streams(fit, b, args.seed + 3, args.draws)
    t = float(np.quantile(np.concatenate([confs[MNL][x].mean(1) for x in fb]), 1 - s))
    k = OBJ[o]
    accs, refs, costs, kept = [], [], [], []
    for bt in bts_ev:
        keep = confs[MNL][bt].mean(1) >= t
        m = np.where(keep, MNL, REF)
        accs.append(100 * float(correct[m[:, None], bt].mean()))
        refs.append(100 * float(correct[REF, bt].mean()))
        costs.append(np.mean(table["first"][str(MNL)][str(b)][k] + np.where(keep, 0, table["sub"][str(REF)][b][k])))
        kept.append(keep.mean())
    return dict(gap_pp=float(np.mean(accs)) - float(np.mean(refs)), leave_share=100 * float(np.mean(kept)),
                saving=100 * (1 - float(np.mean(costs)) / fixed_cost(table, REF, b, o)))


def run_split(tag, correct, labels, confs, pv, preds, table, coarse, fit, ev, args):
    sets = good_sets(correct, labels, fit, preds, coarse)
    r101 = 100 * float(correct[REF, ev].mean())
    fixed_acc = {NAMES[j]: 100 * float(correct[j, ev].mean()) for j in range(8)}
    bts = {b: streams(ev, b, args.seed, args.draws) for b in BATCHES}
    rows = []
    for name, (good, info) in sets.items():
        # ---------------- per image (+ per-model sub-batches for B > 1)
        for o in OBJ:
            row = dict(split=tag, policy=name, kind="per-image", objective=o, **info,
                       good_classes={NAMES[j]: int(good[j].sum()) for j in range(8) if j != REF})
            order = order_of(table, 1, o)
            ch = per_image_choice(good, labels, ev, order)
            acc = 100 * float(correct[ch, ev].mean())
            row.update(acc=acc, gap_pp=acc - r101, gap_ci=boot_gap(correct, ch, ev, args.boot),
                       leave_share=100 * float((ch != REF).mean()), model_share=share_dict(ch), saving={},
                       saving_router={}, acc_by_b={})
            full = np.full(len(labels), REF)
            for b in BATCHES:
                order = order_of(table, b, o)
                full[ev] = per_image_choice(good, labels, ev, order)
                row["acc_by_b"][str(b)] = 100 * float(correct[full[ev], ev].mean())
                fn = lambda ix, f=full.copy(): f[ix]
                R101c = fixed_cost(table, REF, b, o)
                row["saving"][str(b)] = eval_cost(table, fn, bts[b], b, o, R101c)
                row["saving_router"][str(b)] = eval_cost(table, fn, bts[b], b, o, R101c, router="r8w2")
            row["matched"] = baselines(correct, confs, pv, fit, ev, row["leave_share"] / 100, table, bts)
            rows.append(row)
        # ---------------- one model per request, coverage >= q
        for q in QS:
            for o in OBJ:
                row = dict(split=tag, policy=name, kind=f"per-batch q={q}", objective=o, q=q, **info, by_b={})
                for b in BATCHES[1:]:
                    order = order_of(table, b, o)
                    R101c = fixed_cost(table, REF, b, o)
                    accs, refs, rnds, costs, costs_r, ch_all = [], [], [], [], [], []
                    for di, bt in enumerate(bts[b]):
                        cov = good[:, labels[bt]].mean(2)          # 8 x nb
                        ok = cov[order] >= q - 1e-12
                        ch = np.asarray(order)[ok.argmax(0)]
                        accs.append(100 * float(correct[ch[:, None], bt].mean()))
                        refs.append(100 * float(correct[REF, bt].mean()))
                        # same-share random mix: the same per-request choices shuffled across requests
                        chr_ = np.random.default_rng([args.seed + 7, b, di]).permutation(ch)
                        rnds.append(100 * float(correct[chr_[:, None], bt].mean()))
                        costs.append(np.mean([fixed_cost(table, m, b, o) for m in ch]))
                        costs_r.append(np.mean([table["first"]["r8w2"][str(b)][OBJ[o]] +
                                                table["sub"][str(m)][b][OBJ[o]] for m in ch]))
                        ch_all.append(ch)
                    ch_all = np.concatenate(ch_all)
                    leave = 100 * float((ch_all != REF).mean())
                    d = dict(acc=float(np.mean(accs)), gap_pp=float(np.mean(accs)) - float(np.mean(refs)),
                             random_mix_gap_pp=float(np.mean(rnds)) - float(np.mean(refs)), leave_share=leave,
                             model_share=share_dict(ch_all), saving=100 * (1 - float(np.mean(costs)) / R101c),
                             saving_router=100 * (1 - float(np.mean(costs_r)) / R101c))
                    d["batch_rerun"] = batch_rerun(correct, confs, fit, bts[b], b, o, leave / 100, table, args) \
                        if leave > 0 else None
                    row["by_b"][str(b)] = d
                rows.append(row)
    return dict(split=tag, fit_images=int(len(fit)), eval_images=int(len(ev)), r101_acc=r101, fixed_acc=fixed_acc,
                rows=rows)


# ------------------------------------------------------------------ summary

def merge_folds(res_a, res_b):
    """Average the two fold directions row by row (same policy order)."""
    out = []
    for ra, rb in zip(res_a["rows"], res_b["rows"]):
        assert ra["policy"] == rb["policy"] and ra["kind"] == rb["kind"] and ra["objective"] == rb["objective"]
        m = dict(policy=ra["policy"], kind=ra["kind"], objective=ra["objective"], design=ra["design"])
        if ra["kind"] == "per-image":
            for k in ("acc", "gap_pp", "leave_share"):
                m[k] = (ra[k] + rb[k]) / 2
            m["gap_pp_folds"] = [ra["gap_pp"], rb["gap_pp"]]
            m["saving"] = {b: (ra["saving"][b] + rb["saving"][b]) / 2 for b in ra["saving"]}
            m["saving_router"] = {b: (ra["saving_router"][b] + rb["saving_router"][b]) / 2 for b in ra["saving"]}
            ms = {}
            for r in (ra, rb):
                for k, v in r["model_share"].items():
                    ms[k] = ms.get(k, 0) + v / 2
            m["model_share"] = ms
            if ra["matched"] and rb["matched"]:
                m["matched"] = {n: dict(gap_pp=(ra["matched"][n]["gap_pp"] + rb["matched"][n]["gap_pp"]) / 2,
                                        leave_share=(ra["matched"][n]["leave_share"] + rb["matched"][n]["leave_share"]) / 2,
                                        saving={k: (ra["matched"][n]["saving"][k] + rb["matched"][n]["saving"][k]) / 2
                                                for k in ra["matched"][n]["saving"]})
                                for n in ra["matched"]}
            else:
                m["matched"] = None
        else:
            m["by_b"] = {}
            for b in ra["by_b"]:
                x, y = ra["by_b"][b], rb["by_b"][b]
                d = {k: (x[k] + y[k]) / 2 for k in ("acc", "gap_pp", "random_mix_gap_pp", "leave_share", "saving",
                                                    "saving_router")}
                d["batch_rerun"] = None if not (x["batch_rerun"] and y["batch_rerun"]) else \
                    {k: (x["batch_rerun"][k] + y["batch_rerun"][k]) / 2 for k in x["batch_rerun"]}
                m["by_b"][b] = d
        out.append(m)
    return out


def fmt(x, p=1, sign=True):
    return "-" if x is None else (f"{x:+.{p}f}" if sign else f"{x:.{p}f}")


def markdown(res, merged, cal):
    L = ["# Cluster routers, step 1: oracle / perfect-membership kill test (PC cost model)", "",
         "Development screening only: nothing is locked, the test set is not used. The router is replaced by the TRUE "
         "class of each image (Design B) or its TRUE cluster (Design A); good sets / cluster tables are fitted on one "
         "half of development 8k (stratified by class, seed 42) and applied on the other half, then the halves are "
         "swapped and the two directions averaged. Calibration 2k (tables fitted on all of development 8k) is a "
         "secondary check. Costs: PC RTX 2060 cost table of strengths_v1 (FP16), predicted, not timed. "
         "Saving = 1 - cost / fixed ResNet101 cost at the same B; latency savings use the latency cost order, energy "
         "savings the energy cost order. Oracle rows carry NO router cost; the '+router' columns add the ResNet8x2 "
         "router (about 8-14% of R101 at B1-B32 on the PC) as the cost a real membership predictor would add.", "",
         f"R101 accuracy on the evaluation halves: {res['fold1to2']['r101_acc']:.2f}% / {res['fold2to1']['r101_acc']:.2f}%; "
         f"calibration 2k: {cal['r101_acc']:.2f}%.", "",
         "Baselines at matched share leaving R101 (threshold set on the fitting half): cascade = MNv3-L on all images, "
         "lowest max-softmax escalated to R101; pv-sub2 = existing ResNet8x2 pairwise MNv3-L/R101 split (that head was "
         "trained on all of development 8k, so on the dev halves it is in-sample and optimistic; out-of-sample only on "
         "calibration).", ""]
    for o in OBJ:
        L += [f"## Per-image oracle ({o} cost order), average of both fold directions", "",
              "| policy | gap vs R101 (fold a / b) | leaving R101 | models receiving | saving B1 | B8 | B32 | B128 | "
              "+router B1 / B8 / B128 | cascade @ matched share: gap, saving B1 / B8 / B128 | pv-sub2 @ matched: gap, saving B1 / B8 / B128 |",
              "|---|---|---|---|---|---|---|---|---|---|---|"]
        for m in merged:
            if m["kind"] != "per-image" or m["objective"] != o:
                continue
            ms = ", ".join(f"{k} {v:.0f}%" for k, v in sorted(m["model_share"].items(), key=lambda kv: -kv[1]) if k != "R101" and v >= 1)
            mt = m["matched"]
            cs = "-" if not mt else (f"{mt['cascade']['gap_pp']:+.2f} pp, " + " / ".join(
                fmt(mt['cascade']['saving'][f'B{b}_{o}']) for b in (1, 8, 128)) + "%")
            ps = "-" if not mt or "pv-sub2" not in mt else (f"{mt['pv-sub2']['gap_pp']:+.2f} pp, " + " / ".join(
                fmt(mt['pv-sub2']['saving'][f'B{b}_{o}']) for b in (1, 8, 128)) + "%")
            L.append(f"| {m['policy']} | {m['gap_pp']:+.2f} pp ({m['gap_pp_folds'][0]:+.2f} / {m['gap_pp_folds'][1]:+.2f}) | "
                     f"{m['leave_share']:.1f}% | {ms or '-'} | {fmt(m['saving']['1'])}% | {fmt(m['saving']['8'])}% | "
                     f"{fmt(m['saving']['32'])}% | {fmt(m['saving']['128'])}% | "
                     f"{fmt(m['saving_router']['1'])} / {fmt(m['saving_router']['8'])} / {fmt(m['saving_router']['128'])}% | {cs} | {ps} |")
        L.append("")
    for o in OBJ:
        L += [f"## One model per request (coverage >= q, {o} cost order), average of both fold directions", "",
              "Cells: oracle accuracy gap vs R101 (pp) / same-share random-mix gap (pp) / images leaving R101 / "
              "predicted saving without router || MNv3-L->R101 batch-rerun at the same share: gap / saving.", "",
              "| policy | q | B8 | B16 | B32 | B64 | B128 |", "|---|---|---|---|---|---|---|"]
        for m in merged:
            if not m["kind"].startswith("per-batch") or m["objective"] != o:
                continue
            if all(m["by_b"][b]["leave_share"] < 1 for b in m["by_b"]):
                continue

            def cell(d):
                if d["leave_share"] < 0.5:
                    return "R101"
                br = d["batch_rerun"]
                s = f"{d['gap_pp']:+.2f} / {d['random_mix_gap_pp']:+.2f} / {d['leave_share']:.0f}% / {d['saving']:+.0f}%"
                return s + ("" if not br else f" &#124;&#124; {br['gap_pp']:+.2f} / {br['saving']:+.0f}%")
            L.append(f"| {m['policy']} | {m['kind'].split('=')[1]} | " + " | ".join(cell(d) for d in m["by_b"].values()) + " |")
        L.append("")
        L.append("Rows where under 1% of images leave R101 at every B are omitted; 'R101' = under 0.5% leave (see JSON).")
        L.append("")
    L += ["## Calibration 2k check (tables fitted on all development 8k; pv-sub2 out-of-sample here)", "",
          "| policy | objective | gap vs R101 [95% CI] | leaving R101 | saving B1 / B8 / B128 | cascade @ matched: gap, saving B1/B8/B128 | pv-sub2 @ matched: gap, saving B1/B8/B128 |",
          "|---|---|---|---|---|---|---|"]
    for r in cal["rows"]:
        if r["kind"] != "per-image":
            continue
        o = r["objective"]
        mt = r["matched"]
        f3 = lambda d, pre: " / ".join(fmt(d[f"{pre}{b}" if pre else str(b)]) for b in (1, 8, 128))
        cs = "-" if not mt else f"{mt['cascade']['gap_pp']:+.2f} pp, " + " / ".join(fmt(mt['cascade']['saving'][f'B{b}_{o}']) for b in (1, 8, 128)) + "%"
        ps = "-" if not mt or "pv-sub2" not in mt else f"{mt['pv-sub2']['gap_pp']:+.2f} pp, " + " / ".join(fmt(mt['pv-sub2']['saving'][f'B{b}_{o}']) for b in (1, 8, 128)) + "%"
        L.append(f"| {r['policy']} | {o} | {r['gap_pp']:+.2f} [{r['gap_ci'][0]:+.2f}, {r['gap_ci'][1]:+.2f}] | "
                 f"{r['leave_share']:.1f}% | {' / '.join(fmt(r['saving'][str(b)]) for b in (1, 8, 128))}% | {cs} | {ps} |")
    return "\n".join(L)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cx-dev", type=Path, default=ROOT / "artifacts/cx_pc_v1/dev.npz")
    ap.add_argument("--pass-dev", type=Path, default=ROOT / "artifacts/strengths_v1/pass/dev.npz")
    ap.add_argument("--cost", type=Path, default=ROOT / "artifacts/strengths_v1/cost_table.json")
    ap.add_argument("--cifar-meta", type=Path, default=ROOT.parent / "brand_new_pearl/data/cifar-100-python/test")
    ap.add_argument("--out", type=Path, default=ROOT / "artifacts/cluster_routers")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--draws", type=int, default=20)
    ap.add_argument("--boot", type=int, default=1000)
    args = ap.parse_args()
    labels, role, correct, confs, pv, table, coarse, preds = load(args)
    dev, cal = np.flatnonzero(role == 0), np.flatnonzero(role == 1)
    f1, f2 = stratified_folds(labels, dev, args.seed)
    res = {"fold1to2": run_split("fit fold1 -> eval fold2", correct, labels, confs, pv, preds, table, coarse, f1, f2, args),
           "fold2to1": run_split("fit fold2 -> eval fold1", correct, labels, confs, pv, preds, table, coarse, f2, f1, args)}
    calres = run_split("fit dev8k -> eval calibration2k", correct, labels, confs, pv, preds, table, coarse, dev, cal, args)
    merged = merge_folds(res["fold1to2"], res["fold2to1"])
    args.out.mkdir(parents=True, exist_ok=True)
    meta = dict(note=__doc__, folds=dict(seed=args.seed, fold1=len(f1), fold2=len(f2)), draws=args.draws,
                cost_table=str(args.cost), test_used=False)
    (args.out / "oracle.json").write_text(json.dumps(dict(meta=meta, folds=res, merged=merged, calibration=calres),
                                                     indent=1, default=float))
    (args.out / "oracle.md").write_text(markdown(res, merged, calres), encoding="utf-8")
    print("wrote", args.out / "oracle.md")


if __name__ == "__main__":
    main()
