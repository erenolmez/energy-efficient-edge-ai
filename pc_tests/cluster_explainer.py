"""Clustering explainer on the bank12 (12 models, A40 trt_fp16 pipeline B1 costs). Dev 8k (rows 0-7999) fits everything,
calibration 2k (rows 8000-9999) scores it. The official 10k test is NOT opened here. Metrics: accuracy gap to R101, share leaving
R101, predicted saving (A40, router charge = 14% of R101 cost on every image), fallback, lift over a matched-share random mix.
No AUROC / AUC / Brier anywhere.

Usage: python -m pc_tests.cluster_explainer {tsne,heat,gallery,proto}
"""
import json
import pickle
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
ART = ROOT / "artifacts"
OUT = ART / "cluster_routers" / "explainer"
FIG = OUT / "figs"
FIG.mkdir(parents=True, exist_ok=True)
CIFAR = ROOT.parent / "brand_new_pearl" / "data" / "cifar-100-python"
SHORT = ["R18", "R34", "R50", "R101", "MNv3-S", "MNv3-L", "EffB0", "Shuf", "CNx-atto", "CNx-femto", "LCNet", "MViT-S"]
REF = 3
BUDGET = 1.0
CH = 0.14
DEV = np.arange(8000)
CAL = np.arange(8000, 10000)


def load_core():
    z = np.load(ART / "bank12_v1/bank12_dev.npz")
    names = [str(n) for n in z["names"]]
    lab = z["labels"].astype(int)
    assert (z["role"][:8000] == 0).all() and (z["role"][8000:] == 1).all()
    C = z["logits"].argmax(2) == lab[None]                       # 12 x 10000
    cj = json.loads((ART / "bank12_v1/a40_v1/costs_pipeline.json").read_text())
    lat, en = np.zeros(12), np.zeros(12)
    for r in cj["rows"]:
        if r["variant"] == "trt_fp16" and r["level"] == "pipeline" and r["batch"] == 1:
            m = names.index(r["model"])
            lat[m], en[m] = r["latency_ms"], r["energy_mj_per_image"]
    assert (lat > 0).all()
    f = np.load(ART / "strengths_v1/pass/dev.npz")
    r8 = np.concatenate([f["feats"], f["rconf"][:, None]], 1).astype(np.float32)
    zf = np.load(ART / "cluster_routers/v2/feats_dev.npz")
    assert (zf["labels"] == lab).all()
    return dict(C=C, lab=lab, lat=lat, en=en, r8=r8, hand=zf["hand"].astype(np.float32), r18=zf["r18in"].astype(np.float32), names=names)


def groups_maps(lab):
    from pc_tests import cluster_v2_groups as G
    fine = G.fine_names(str(CIFAR))
    sem = None
    for nm in ("SEMANTIC7",):
        d = getattr(G, nm)
        inv = {}
        for gi, (g, words) in enumerate(d.items()):
            for w in (words.split() if isinstance(words, str) else words):
                inv[w] = gi
        sem = np.array([inv.get(fine[c], -1) for c in range(100)])
    t = pickle.load(open(CIFAR / "test", "rb"), encoding="latin1")
    tl, tc = np.array(t["fine_labels"]), np.array(t["coarse_labels"])
    sup = np.zeros(100, int)
    for c in range(100):
        sup[c] = tc[tl == c][0]
    return sem[lab], sup[lab], list(getattr(G, "SEMANTIC7").keys()), fine


def km(X, k, seed=42, pca=64):
    from sklearn.cluster import KMeans
    from sklearn.decomposition import PCA
    mu, sd = X[DEV].mean(0), X[DEV].std(0) + 1e-6
    Z = (X - mu) / sd
    if Z.shape[1] > pca:
        Z = PCA(pca, random_state=seed).fit(Z[DEV]).transform(Z)
    m = KMeans(k, n_init=10, random_state=seed).fit(Z[DEV])
    return m.predict(Z).astype(int)


def err_km(C, k=8, seed=42):
    from sklearn.cluster import KMeans
    X = C.T.astype(np.float32)
    m = KMeans(k, n_init=10, random_state=seed).fit(X[DEV])
    return m.predict(X).astype(int)


def metric_z(D):
    import torch
    from torch import nn
    p = torch.load(ART / "cluster_routers/metric_embedding/routers/heads/r8w2_M-supcon-a1.pt", map_location="cpu")
    dim = p["dim"]
    s = p["state"]
    trunk = nn.Sequential(nn.Linear(dim + 1, 128), nn.ReLU(), nn.Linear(128, 32))
    trunk.load_state_dict({k[len("trunk."):]: v for k, v in s.items() if k.startswith("trunk.")})
    f = np.load(ART / "strengths_v1/pass/dev.npz")
    x = torch.as_tensor(np.concatenate([f["feats"], f["rconf"][:, None]], 1), dtype=torch.float32)
    x = (x - s["mu"]) / s["sd"]
    with torch.no_grad():
        z = torch.nn.functional.normalize(trunk(x), dim=1).numpy()
    return z


def all_clusterings(D):
    sem7, sup20, semnames, fine = groups_maps(D["lab"])
    cl = {
        "semantic-7": sem7,
        "superclass20": sup20,
        "vis-hand k=8": km(D["hand"], 8),
        "vis-r18in k=8": km(D["r18"], 8),
        "error-pattern k=8": err_km(D["C"], 8),
        "metric-embedding k=8": None,
    }
    z = metric_z(D)
    from sklearn.cluster import KMeans
    cl["metric-embedding k=8"] = KMeans(8, n_init=10, random_state=42).fit(z[DEV]).predict(z).astype(int)
    return cl, semnames


def best_cost_model(D, gid):
    """for each cluster: cheapest model whose dev accuracy is within 1 pp of R101 in that cluster (ties: first)."""
    C, lat = D["C"], D["lat"]
    out = {}
    for g in np.unique(gid):
        m = DEV[gid[DEV] == g]
        acc = C[:, m].mean(1)
        ok = np.flatnonzero(acc >= acc[REF] - BUDGET / 100)
        out[g] = int(ok[np.argmin(lat[ok])])
    return out


# ---------------------------------------------------------------------------------------------- fig 1
def tsne(D, cl):
    from sklearn.decomposition import PCA
    from sklearn.manifold import TSNE
    emb = {}
    for nm, X in (("ResNet8x2 router features", D["r8"]), ("frozen ImageNet-ResNet18 features", D["r18"])):
        Z = (X - X.mean(0)) / (X.std(0) + 1e-6)
        Z = PCA(50, random_state=0).fit_transform(Z)
        emb[nm] = TSNE(2, perplexity=40, init="pca", random_state=0, learning_rate="auto").fit_transform(Z)
        print("tsne", nm, flush=True)
    np.savez(OUT / "tsne.npz", **{k.split()[0]: v for k, v in emb.items()})
    cm = plt.get_cmap("tab10")
    cm20 = plt.get_cmap("tab20")
    cl = dict(cl)
    bm = best_cost_model(D, D["C"].argmax(0) * 0)  # placeholder, replaced below
    # best cost-effective model per image = cheapest model correct (oracle), else R101
    lat = D["lat"]
    order = np.argsort(lat)
    best = np.full(10000, REF)
    for i in range(10000):
        for m in order:
            if D["C"][m, i]:
                best[i] = m
                break
    cl["best cost-effective model (oracle)"] = best
    for ename, E in emb.items():
        tag = ename.split()[0]
        fig, axs = plt.subplots(2, 4, figsize=(20, 10))
        for ax, (cn, g) in zip(axs.ravel(), cl.items()):
            u = np.unique(g)
            cmap = cm20 if len(u) > 10 else cm
            for j, v in enumerate(u):
                s = g == v
                ax.scatter(E[s, 0], E[s, 1], s=2, color=cmap(j % cmap.N), label=SHORT[v] if cn.startswith("best") else str(v), alpha=0.7, rasterized=True)
            ax.set_title(cn, fontsize=11)
            ax.set_xticks([]); ax.set_yticks([])
            if cn.startswith("best") or len(u) <= 8:
                ax.legend(markerscale=5, fontsize=7, loc="lower right", ncol=2)
        for ax in axs.ravel()[len(cl):]:
            ax.axis("off")
        fig.suptitle("t-SNE of %s (dev 8k + calibration 2k), coloured by cluster / best model" % ename, fontsize=14)
        fig.tight_layout()
        fig.savefig(FIG / ("fig1_tsne_%s.png" % tag), dpi=150)
        plt.close(fig)


# ---------------------------------------------------------------------------------------------- fig 2
def heat(D, cl, semnames):
    C = D["C"]
    for cn in ("semantic-7", "vis-r18in k=8", "error-pattern k=8", "metric-embedding k=8", "vis-hand k=8"):
        g = cl[cn]
        u = np.unique(g)
        M, n = [], []
        for v in u:
            m = CAL[g[CAL] == v]
            n.append(len(m))
            M.append(100 * (C[:, m].mean(1) - C[REF, m].mean()))
        M = np.array(M)
        fig, ax = plt.subplots(figsize=(11, 0.55 * len(u) + 2.5))
        im = ax.imshow(M, cmap="RdBu", vmin=-15, vmax=15, aspect="auto")
        for i in range(M.shape[0]):
            for j in range(M.shape[1]):
                ax.text(j, i, "%+.0f" % M[i, j], ha="center", va="center", fontsize=7)
        ax.set_xticks(range(12)); ax.set_xticklabels(SHORT, rotation=45, ha="right")
        rl = [("%s (n=%d)" % (semnames[v] if cn == "semantic-7" else "c%d" % v, n[i])) + "  R101 %.0f%%" % (100 * C[REF, CAL[g[CAL] == v]].mean())
              for i, v in enumerate(u)]
        ax.set_yticks(range(len(u))); ax.set_yticklabels(rl, fontsize=8)
        fig.colorbar(im, ax=ax, label="accuracy minus R101 in this cluster (pp)")
        ax.set_title("Per-cluster accuracy vs ResNet101 - %s (calibration 2k; clusters fit on dev 8k)" % cn)
        fig.tight_layout()
        fig.savefig(FIG / ("fig2_heat_%s.png" % cn.replace(" ", "_").replace("=", "")), dpi=150)
        plt.close(fig)


# ---------------------------------------------------------------------------------------------- fig 3
def split_images():
    from hpc.clean_protocol import make_split
    d = pickle.load(open(CIFAR / "train", "rb"), encoding="latin1")
    ix = make_split(d["fine_labels"], 42)["indices"]
    order = ix["classifier_validation"] + ix["router_train"] + ix["router_calibration"]
    assert (np.array(d["fine_labels"])[order[:8000]] == np.load(ART / "bank12_v1/bank12_dev.npz")["labels"][:8000]).all()
    imgs = np.array(d["data"]).reshape(-1, 3, 32, 32).transpose(0, 2, 3, 1)
    return imgs[order]


def gallery(D, cl, semnames):
    imgs = split_images()
    fine = groups_maps(D["lab"])[3]
    rng = np.random.default_rng(0)
    for cn in ("vis-r18in k=8", "vis-hand k=8", "error-pattern k=8", "semantic-7"):
        g = cl[cn]
        u = np.unique(g)
        fig, axs = plt.subplots(len(u), 8, figsize=(10, 1.35 * len(u)))
        for r, v in enumerate(u):
            m = DEV[g[DEV] == v]
            pick = rng.choice(m, 8, replace=False)
            for c, i in enumerate(pick):
                a = axs[r, c]
                a.imshow(imgs[i], interpolation="nearest")
                a.set_xticks([]); a.set_yticks([])
                a.set_xlabel(fine[D["lab"][i]], fontsize=5.5, labelpad=1)
            nm = semnames[v] if cn == "semantic-7" else "cluster %d" % v
            acc = D["C"][REF, m].mean() * 100
            axs[r, 0].set_ylabel("%s\nn=%d\nR101 %.0f%%" % (nm, len(m), acc), fontsize=7, rotation=0, ha="right", va="center")
        fig.suptitle("Random members of each cluster, %s (dev 8k)" % cn, fontsize=12)
        fig.tight_layout(rect=(0.04, 0, 1, 0.98))
        fig.savefig(FIG / ("fig3_gallery_%s.png" % cn.replace(" ", "_").replace("=", "")), dpi=150)
        plt.close(fig)


# ---------------------------------------------------------------------------------------------- prototypes
def evaluate(D, gid_fit, gid_cal, cost_override=None):
    """gid_fit: cluster ids on dev rows (len 10000 array, used on DEV), gid_cal: membership used to route cal rows.
    delta grid; lock = cheapest delta whose calibration gap >= -1 pp (cal-locked, optimistic)."""
    C, lat, en = D["C"], D["lat"], D["en"]
    charge_l, charge_e = CH * lat[REF], CH * en[REF]
    ref_acc = 100 * C[REF, CAL].mean()
    acc_dev = {g: C[:, DEV[gid_fit[DEV] == g]].mean(1) for g in np.unique(gid_fit[DEV])}
    rows = []
    for delta in [0, .5, 1, 1.5, 2, 3, 4, 5, 7, 10, 15, 100]:
        assign = {}
        for g, a in acc_dev.items():
            ok = np.flatnonzero(a >= a[REF] - delta / 100 - 1e-12)
            assign[g] = int(ok[np.argmin(lat[ok])])
        mod = np.array([assign.get(g, REF) for g in gid_cal[CAL]])
        got = C[mod, CAL]
        acc = 100 * got.mean()
        share = np.bincount(mod, minlength=12) / len(mod)
        rnd = 100 * (share @ C[:, CAL].mean(1))
        cost_l = np.mean(charge_l + lat[mod])
        cost_e = np.mean(charge_e + en[mod])
        rows.append(dict(delta=delta, acc=acc, gap=acc - ref_acc, leave=100 * float((mod != REF).mean()),
                         save_lat=100 * (1 - cost_l / lat[REF]), save_en=100 * (1 - cost_e / en[REF]),
                         lift=acc - rnd, shares={SHORT[m]: round(100 * float(s), 1) for m, s in enumerate(share) if s > 0}))
    ok = [r for r in rows if r["gap"] >= -BUDGET - 1e-9 and r["leave"] > 0 and r["save_lat"] > 0]
    # fixed models compete
    fx = [j for j in range(12) if 100 * C[j, CAL].mean() >= ref_acc - BUDGET and j != REF]
    fix_save = max([100 * (1 - lat[j] / lat[REF]) for j in fx], default=0.0)
    best = max(ok, key=lambda r: r["save_lat"]) if ok else None
    fallback = best is None or best["save_lat"] <= fix_save
    return dict(best=best, fallback=bool(fallback), best_fixed_save=fix_save, grid=rows)


def predict_membership(D, g_true, kind):
    from sklearn.decomposition import PCA
    from sklearn.linear_model import LogisticRegression
    from sklearn.neighbors import KNeighborsClassifier
    X = D["r8"]
    Z = (X - X[DEV].mean(0)) / (X[DEV].std(0) + 1e-6)
    Z = PCA(32, random_state=0).fit(Z[DEV]).transform(Z)
    if kind == "knn":
        clf = KNeighborsClassifier(25).fit(Z[DEV], g_true[DEV])
    else:
        clf = LogisticRegression(max_iter=300, C=0.5).fit(Z[DEV], g_true[DEV])
    out = g_true.copy()
    out[CAL] = clf.predict(Z[CAL])
    return out, float((out[CAL] == g_true[CAL]).mean() * 100)


def proto(D, cl):
    from sklearn.cluster import KMeans, SpectralClustering
    from sklearn.decomposition import PCA
    from sklearn.mixture import GaussianMixture
    from sklearn.neighbors import KNeighborsClassifier
    X = D["r8"]
    Z = (X - X[DEV].mean(0)) / (X[DEV].std(0) + 1e-6)
    Z = PCA(20, random_state=0).fit(Z[DEV]).transform(Z)
    new = {}
    for k in (8, 12):
        g = GaussianMixture(k, covariance_type="diag", n_init=3, random_state=0).fit(Z[DEV])
        new["GMM k=%d (ResNet8x2)" % k] = g.predict(Z)
        print("gmm", k, flush=True)
    for k in (8, 12):
        sc = SpectralClustering(k, affinity="nearest_neighbors", n_neighbors=15, assign_labels="kmeans", random_state=0).fit(Z[DEV])
        full = np.zeros(10000, int)
        full[DEV] = sc.labels_
        full[CAL] = KNeighborsClassifier(15).fit(Z[DEV], sc.labels_).predict(Z[CAL])
        new["spectral k=%d (ResNet8x2)" % k] = full
        print("spectral", k, flush=True)
    for k in (8, 12):
        new["bank12-correctness km k=%d" % k] = err_km(D["C"], k)
    rel = np.concatenate([D["C"].T.astype(np.float32), (D["C"].T ^ D["C"][REF][:, None]).astype(np.float32)], 1)
    new["R101-correctness km k=8"] = KMeans(8, n_init=10, random_state=42).fit(np.stack([D["C"][REF].astype(np.float32), D["C"][:REF].mean(0), D["C"][REF + 1:].mean(0)], 1)[DEV]).predict(
        np.stack([D["C"][REF].astype(np.float32), D["C"][:REF].mean(0), D["C"][REF + 1:].mean(0)], 1))
    res = {}
    methods = {**{k: v for k, v in cl.items() if k not in ("metric-embedding k=8",)}, **new, "metric-embedding k=8": cl["metric-embedding k=8"]}
    for name, g in methods.items():
        row = {}
        row["oracle"] = evaluate(D, g, g)               # perfect membership (uses labels/correctness at test time: ceiling only)
        feature_based = name.startswith(("vis-", "GMM", "spectral", "metric"))
        for kind in ("knn", "logreg"):
            gp, macc = predict_membership(D, g, kind)
            row["pred-" + kind] = evaluate(D, g, gp)
            row["pred-" + kind]["membership_acc"] = macc
        row["feature_based"] = feature_based
        res[name] = row
        b = row["pred-knn"]["best"]
        print(name, "oracle", None if row["oracle"]["best"] is None else round(row["oracle"]["best"]["save_lat"], 1),
              "knn", None if b is None else (round(b["gap"], 2), round(b["save_lat"], 1)), flush=True)
    return res


def main():
    st = sys.argv[1:] or ["tsne", "heat", "gallery", "proto"]
    D = load_core()
    cl, semnames = all_clusterings(D)
    np.savez(OUT / "clusterings.npz", **{k: v for k, v in cl.items()})
    if "tsne" in st:
        tsne(D, cl)
    if "heat" in st:
        heat(D, cl, semnames)
    if "gallery" in st:
        gallery(D, cl, semnames)
    if "proto" in st:
        res = proto(D, cl)
        (OUT / "proto_results.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
