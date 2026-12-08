"""Stage 3 (CPU): the Taylor et al. premodel evaluated the way the paper does: 10-fold cross-validation over the 50k ILSVRC2012 validation images
(each fold: premodel fitted on 45k, tested on 5k). Uses saved per-image predictions, saved features and a per-model cost table; no GPU, no ImageNet train.
Per fold, on the 45k training images only:
  1. optimal model of an image = the fastest model (under the cost table) whose top-1 is correct ("Failure" if none of the pool is)
  2. pool = Algorithm 1: most-often-optimal model first, then the model best on the images the pool still gets wrong, stop when the pool's
     top-1 coverage gain is < theta (0.5 pp)   [variants: forced 3 models, all 14]
  3. features: the paper's 7 (n_keypoints, avg_perceived_brightness, hue1, contrast, area_by_perim, edge_length1, aspect_ratio),
     or the paper's selection re-run on the training fold: Pearson filter |r|>0.75 (greedy, in feature order), then greedy forward selection to 7 by 5-NN accuracy
     in predicting the optimal label (2-fold CV on a 10k subsample of the training fold). min-max scaling with training min/max.
  4. one Euclidean 5-NN per pool model in pool order, neighbours shared; KNN-j says "yes" when >= 3 of 5 neighbours have optimal label j; first yes wins.
     If every KNN says no: `prespec` = the pool's most accurate model on the training fold (the paper's "pre-specified model"), or `failure` = no inference (counted wrong).
Reported on the held-out 5k of each fold, mean over folds (+- std): top-1 / top-5 of the system, premodel accuracy (chosen == optimal label),
per-level KNN accuracy (as the paper's 95.8 / 80.1 / 72.3), model share, mean time = chosen model's cost + measured premodel overhead,
mean energy (if the cost table has it), speedup and accuracy gain over the most accurate single model. Also: every single model, oracle over the pool and over all 14, a same-share random mix.
The accuracy gain is reported absolute (pp) and relative (%), because the paper's 7.52% matches a relative gain."""
import argparse, json, sys, time
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).parent))
from ti_common import PAPER_ORDER, read_manifest
p = argparse.ArgumentParser()
p.add_argument("--manifest", required=True); p.add_argument("--preds", required=True, help="dir with pred_<model>.npy")
p.add_argument("--features", required=True, help="features29.npy"); p.add_argument("--names", help="names.json next to features")
p.add_argument("--costs", required=True, help="costs_*.json from ti_collect.py costs"); p.add_argument("--cost-key", default="ms", help="ms | mj_active | mj_total: which cost defines 'fastest'/'cheapest'")
p.add_argument("--feature-ms", type=float, required=True, help="measured per-image feature extraction time (ms) on the target host (ti_features.py time)")
p.add_argument("--out", required=True); p.add_argument("--folds", type=int, default=10); p.add_argument("--seed", type=int, default=0)
p.add_argument("--theta", type=float, default=0.5); p.add_argument("--k", type=int, default=5); p.add_argument("--votes", type=int, default=3)
p.add_argument("--no-reselect", action="store_true"); p.add_argument("--max-n", type=int, help="debug")
a = p.parse_args(); out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
paths, y = read_manifest(a.manifest)
F = np.load(a.features).astype(np.float32); NM = json.load(open(a.names)) if a.names else None
from ti_features import NAMES as FN
PAPER7 = [FN.index(n) for n in ["n_keypoints", "avg_perceived_brightness", "hue1", "contrast", "area_by_perim", "edge_length1", "aspect_ratio"]]
models = [m for m in PAPER_ORDER if (Path(a.preds) / f"pred_{m}.npy").exists()]; M = len(models)
P = np.stack([np.load(Path(a.preds) / f"pred_{m}.npy") for m in models], 1)           # n x M x 5
if a.max_n: P, y, F = P[:a.max_n], y[:a.max_n], F[:a.max_n]
n = len(y); C1 = (P[:, :, 0] == y[:, None]); C5 = (P == y[:, None, None]).any(2)
cj = json.load(open(a.costs)); cost = np.array([cj["models"][m][a.cost_key] for m in models], dtype=np.float64)
en = np.array([cj["models"][m].get("mj_active", np.nan) for m in models]); entot = np.array([cj["models"][m].get("mj_total", np.nan) for m in models])
print(f"{n} images, {M} models, cost = {a.cost_key} ({cj['device']}), feature extraction {a.feature_ms:.1f} ms/image", flush=True)

def knn_idx(db, q, k):
    out = np.zeros((len(q), k), np.int64); d2 = (db ** 2).sum(1)
    for s in range(0, len(q), 500):
        qq = q[s:s + 500]; d = d2[None] - 2 * qq @ db.T                              # + |q|^2 constant per row
        idx = np.argpartition(d, k, axis=1)[:, :k]; dd = np.take_along_axis(d, idx, 1); out[s:s + 500] = np.take_along_axis(idx, np.argsort(dd, 1, kind="stable"), 1)
    return out

def optimal(C, pool, tr):
    lab = np.full(len(C), -1)
    for j in sorted(pool, key=lambda j: cost[j], reverse=True): lab[C[:, j]] = j       # fastest correct wins (processed last)
    return lab
def greedy(C, order_stop):
    opt = optimal(C, range(M), None); cnt = np.bincount(opt[opt >= 0], minlength=M); pool = [int(cnt.argmax())]; cov = C[:, pool].any(1).mean(); log = [(models[pool[0]], 100 * cov)]
    while len(pool) < M:
        rest = [j for j in range(M) if j not in pool]; gains = [C[:, pool + [j]].any(1).mean() - cov for j in rest]
        if order_stop and 100 * max(gains) < a.theta: break
        pool.append(rest[int(np.argmax(gains))]); cov = C[:, pool].any(1).mean(); log.append((models[pool[-1]], 100 * cov))
    return pool, log
def select_features(Ftr, lab, rng):
    cor = np.corrcoef(Ftr.T); cor = np.nan_to_num(cor); keep = []
    for f in range(Ftr.shape[1]):
        if all(abs(cor[f, g]) <= 0.75 for g in keep): keep.append(f)
    sub = rng.choice(len(Ftr), min(10000, len(Ftr)), replace=False); S = Ftr[sub]; L = lab[sub]; half = len(S) // 2; chosen = []
    def acc(cols):
        c = np.array(cols); r = 0
        for tr_, te_ in ((slice(0, half), slice(half, None)), (slice(half, None), slice(0, half))):
            nb = knn_idx(S[tr_][:, c], S[te_][:, c], a.k); v = L[tr_][nb]
            pr = np.array([np.bincount(row + 1, minlength=M + 1).argmax() - 1 for row in v]); r += (pr == L[te_]).mean() / 2
        return r
    while len(chosen) < min(7, len(keep)):
        best = max((acc(chosen + [f]), f) for f in keep if f not in chosen); chosen.append(best[1])
    return keep, chosen
def minmax(Ftr, cols):
    lo, hi = Ftr[:, cols].min(0), Ftr[:, cols].max(0); return lambda X: (X[:, cols] - lo) / np.maximum(hi - lo, 1e-9)

perm = np.random.default_rng(a.seed).permutation(n); folds = np.array_split(perm, a.folds); rng = np.random.default_rng(1)
t_knn = {}; rows = []
for fi, te in enumerate(folds):
    tr = np.setdiff1d(perm, te, assume_unique=True); Ctr = C1[tr]; t0 = time.time()
    pool_algo, plog = greedy(Ctr, True); pool_all, _ = greedy(Ctr, False)
    variants = {"paper-algo": pool_algo, "pool3": pool_all[:3], "all14": pool_all}
    if variants["pool3"] == variants["paper-algo"]: del variants["pool3"]
    fsets = {"paper7": PAPER7}
    if not a.no_reselect:
        lab_all = optimal(Ctr, pool_algo, None); keep, chosen = select_features(F[tr], lab_all, rng); fsets["reselect7"] = chosen
        if fi == 0: print("pearson-filtered:", len(keep), "kept;", "re-selected:", [FN[c] for c in chosen], flush=True)
    for fs_name, cols in fsets.items():
        sc = minmax(F[tr], cols); Xtr, Xte = sc(F[tr]), sc(F[te]); nb = knn_idx(Xtr, Xte, a.k)
        if fi == 0 and fs_name == "paper7":
            q = Xte[:200]; t = time.perf_counter(); [knn_idx(Xtr, q[i:i + 1], a.k) for i in range(200)]; t_knn["ms"] = 1e3 * (time.perf_counter() - t) / 200
        for vn, pool in variants.items():
            lab = optimal(C1[tr], pool, None); votes = {j: (lab[nb] == j).sum(1) for j in pool}
            accpool = [C1[tr][:, j].mean() for j in pool]; prespec = pool[int(np.argmax(accpool))]
            ch = np.full(len(te), -2); levels = []; opt_te = optimal(C1[te], pool, None)
            for j in pool:
                free = ch == -2; say = (votes[j] >= a.votes) & free; tgt = (opt_te == j)           # KNN-j binary accuracy on images still unassigned
                levels.append(float(((votes[j] >= a.votes) == tgt)[free].mean()) if free.any() else np.nan)
                ch[say] = j
            rejected = ch == -2
            for fb in ("prespec", "failure"):
                c = np.where(rejected, prespec if fb == "prespec" else -1, ch); run = c >= 0
                ok1 = np.zeros(len(te), bool); ok5 = np.zeros(len(te), bool); ok1[run] = C1[te][run, c[run]]; ok5[run] = C5[te][run, c[run]]
                tm = np.where(run, cost[np.maximum(c, 0)], 0.0) + a.feature_ms + t_knn.get("ms", 0.0)
                eg = np.where(run, en[np.maximum(c, 0)], 0.0); eg_t = np.where(run, entot[np.maximum(c, 0)], 0.0)
                target_match = (c == opt_te)                                                           # premodel accuracy: chosen == optimal (Failure matches a rejection)
                shares = {models[j]: float((c == j).mean()) for j in pool}; shares["all-KNNs-said-no"] = float(rejected.mean())
                rows.append(dict(fold=fi, feats=fs_name, pool=vn, fb=fb, top1=100 * ok1.mean(), top5=100 * ok5.mean(), premodel_acc=100 * target_match.mean(), time_ms=tm.mean(), time_ms_models_only=(tm - a.feature_ms - t_knn.get("ms", 0.0)).mean(),
                                 energy_active_mj=float(eg.mean()), energy_total_mj=float(eg_t.mean()), levels=levels, pool_models=[models[j] for j in pool], shares=shares, rejected=float(rejected.mean())))
    print(f"fold {fi} done {time.time()-t0:.0f}s pool {[models[j] for j in pool_algo]}", flush=True)
# ---------------------------------------------------------------- baselines on all images (no training needed) and report
best = int(np.argmax(C1.mean(0))); L = ["# Taylor et al. premodel replicated on ILSVRC2012 val (10-fold CV, 5k test images per fold)", "",
 f"Costs: `{a.costs}` key `{a.cost_key}` ({cj['device']}); feature extraction {a.feature_ms:.1f} ms/image (measured, 1 thread) + kNN query {t_knn.get('ms', float('nan')):.2f} ms. Time of a row = chosen model + that overhead.",
 "Model weights are PyTorch stand-ins for the paper's TF-slim models (see mapping); absolute numbers are not the paper's.", "",
 "## Single models (all 50k images)", "", "| model | top-1 | top-5 | cost | active energy mJ |", "|---|---|---|---|---|"]
for j in np.argsort(cost): L.append(f"| {models[j]} | {100*C1[:, j].mean():.2f} | {100*C5[:, j].mean():.2f} | {cost[j]:.2f} | {en[j]:.1f} |")
L += ["", f"Most accurate single model: **{models[best]}** top-1 {100*C1[:, best].mean():.2f}, cost {cost[best]:.2f}. Fastest: {models[int(np.argmin(cost))]}.",
      f"Oracle over all {M} models (some model right): top-1 {100*C1.any(1).mean():.2f}. Per-fold pools (fold 0): see results.json.", ""]
res = {}
import itertools
for key in sorted({(r["feats"], r["pool"], r["fb"]) for r in rows}):
    rr = [r for r in rows if (r["feats"], r["pool"], r["fb"]) == key]; m = lambda f: (float(np.mean([r[f] for r in rr])), float(np.std([r[f] for r in rr])))
    res["/".join(key)] = {f: m(f) for f in ("top1", "top5", "premodel_acc", "time_ms", "time_ms_models_only", "energy_active_mj", "energy_total_mj", "rejected")}
    res["/".join(key)]["levels"] = np.nanmean([r["levels"] + [np.nan] * (M - len(r["levels"])) for r in rr], 0).tolist(); res["/".join(key)]["pool_fold0"] = rr[0]["pool_models"]; res["/".join(key)]["shares_fold0"] = rr[0]["shares"]
bt, bc = 100 * C1[:, best].mean(), cost[best]
L += ["## Premodel (mean over folds +- std over folds)", "", f"Gain vs {models[best]}: top-1 {bt:.2f}, cost {bc:.2f} ms (no overhead), active energy {en[best]:.1f} mJ.", "",
      "| features | pool | if all KNNs say no | top-1 | gain pp | gain % | top-5 | premodel acc | time | speedup | time (models only) | speedup (models only) | active energy mJ | rejected % |", "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
for k, v in res.items():
    f, pl, fb = k.split("/"); g = v["top1"][0] - bt
    L.append(f"| {f} | {pl} | {fb} | {v['top1'][0]:.2f} ± {v['top1'][1]:.2f} | {g:+.2f} | {100*g/bt:+.2f} | {v['top5'][0]:.2f} | {v['premodel_acc'][0]:.1f} | {v['time_ms'][0]:.2f} | {bc/v['time_ms'][0]:.2f}x | {v['time_ms_models_only'][0]:.2f} | {bc/v['time_ms_models_only'][0]:.2f}x | {v['energy_active_mj'][0]:.1f} | {100*v['rejected'][0]:.1f} |")
L += ["", "## Pool and per-level KNN accuracy (paper: pool MobileNet_v1_100, Inception_v4, ResNet_v1_152; level accuracies 95.8 / 80.1 / 72.3 %)", ""]
for k, v in res.items():
    if k.endswith("/prespec"): L.append(f"- {k}: pool (fold 0) {', '.join(v['pool_fold0'])}; level accuracy % " + ", ".join(f"{100*x:.1f}" for x in v["levels"][:len(v["pool_fold0"])] if x == x) + f"; shares (fold 0) {v['shares_fold0']}")
(out / "SUMMARY.md").write_text("\n".join(L) + "\n", encoding="utf-8"); (out / "results.json").write_text(json.dumps(dict(res=res, rows=rows), indent=1, default=float)); print("\n".join(L))
