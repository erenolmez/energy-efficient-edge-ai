"""Cluster routing ideas on the 12-model bank (development + calibration only; the official test set is never opened).

Stages (run in this order; every stage after `feats` is numpy only):
  feats    extract frozen features for the 10k development rows (8k fit + 2k calibration), same row order as bank12_dev.npz:
             r8    ResNet8x2 router trunk (128-d, 32 px)            -> charged at --r8-cost (default 0.14 of R101, measured A40 B1 router)
             dino  DINO ViT-S/16 (384-d, 32 px upsampled to 224)     -> charged at its measured eager-GPU B1 cost ratio to R101 (flagged estimate)
             clip  CLIP ViT-B/16 (512-d)                              -> same
  soft     soft clusters: router predicts probabilities over clusters, E[correct_m] = q @ T[:, m], choose the cheapest model whose expectation
           is within d of R101's; compared with the hard argmax cluster policy (same clusters, same head)
  hier     two stage: easy-for-everyone head, then clusters inside the hard part (hard and soft versions)
  deep     clusters learned jointly with the router (latent-cluster model: net -> softmax over K clusters, learned table T[K, M], BCE on the
           observed correctness of all 12 models), no k-means target; clusters are predictable by construction
  kselect  predictability-aware k: choose k (and clustering family) by 5-fold cross-fitted saving on the 8k fit rows only, then lock that one choice
  batch    cluster-then-batch queue simulation on the calibration rows for the best soft arm
  all      soft, hier, deep, kselect, batch

Protocol: heads are fit on role 0 (85% train, 15% early-stopping holdout), tables T on role 0 rows; the lock uses the 2k calibration rows (role 1):
cheapest-saving knob whose 95% image-bootstrap lower bound of (routed - R101) >= -1 pp; if none saves anything it is a FALLBACK to R101 and reported as one.
GO = lock passes, saving beats the best passing same-share random mix, and the lift CI over that mix excludes 0.
Cost: A40 TensorRT FP16 pipeline costs (costs_pipeline.json) at B1; the router is charged per image (rel cost = model/R101 + router overhead).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

REF_NAME = "resnet101"
DG = np.concatenate([[0.0], np.geomspace(0.002, 0.3, 30)])
CIFAR_ORDER = ("classifier_validation", "router_train", "router_calibration")


# ----------------------------------------------------------------------------------------------- lock helpers
def load_costs(path, names):
    rows = [r for r in json.load(open(path))["rows"] if r.get("variant") == "trt_fp16"]
    key = {"latency": "ms_per_image", "energy": "energy_mj_per_image"}
    out = {o: {} for o in key}
    for o, k in key.items():
        for B in sorted({int(r["batch"]) for r in rows}):
            d = {r["model"]: r[k] for r in rows if int(r["batch"]) == B and r.get(k) is not None}
            if all(n in d for n in names):
                out[o][B] = np.array([d[n] for n in names], dtype=np.float64)
    return out


class Boot:
    def __init__(s, n, nboot=1000, seed=0):
        s.W = np.random.default_rng(seed).poisson(1.0, size=(nboot, n)).astype(np.float32)
        s.Ws = s.W.sum(1)

    def ci(s, d):
        d = np.asarray(d, dtype=np.float32)
        bs = (s.W @ d) / s.Ws
        return float(100 * d.mean()), float(100 * np.percentile(bs, 2.5)), float(100 * np.percentile(bs, 97.5))


def lock(cands, boot, yref, budget=1.0):
    best, seen = None, set()
    for knob, r, q, mix in cands:
        key = (round(float(np.sum(r)), 3), round(float(np.sum(q)), 3))
        if key in seen:
            continue
        seen.add(key)
        g, lo, _ = boot.ci(r - yref)
        save = 100 * (1 - float(np.mean(q)))
        if lo >= -budget and (best is None or save > best["saving"]):
            l, llo, lhi = boot.ci(r - mix)
            best = dict(knob=knob, gap=g, gap_lo=lo, saving=save, lift=l, lift_lo=llo, lift_hi=lhi)
    if best is None or best["saving"] <= 0:
        return dict(fallback=True, gap=0.0, saving=0.0)
    return dict(best, fallback=False)


def random_mix(Cu, yref, rel, ref, boot, budget=1.0):
    best = dict(saving=0.0, model=None, share=0.0)
    for j in range(Cu.shape[1]):
        if j == ref or rel[j] >= 1:
            continue
        for s in np.arange(0.01, 1.001, 0.01):
            _, lo, _ = boot.ci((1 - s) * yref + s * Cu[:, j] - yref)
            if lo < -budget:
                break
            sv = 100 * s * (1 - rel[j])
            if sv > best["saving"]:
                best = dict(saving=float(sv), model=int(j), share=float(s))
    return best


def go_rule(res, rm):
    return (not res["fallback"]) and res["saving"] > rm["saving"] and res["lift_lo"] > 0


# ----------------------------------------------------------------------------------------------- data
class Data:
    def __init__(self, bank, costs, feats=None):
        z = np.load(bank)
        self.names = [str(n) for n in z["names"]]
        self.labels = z["labels"].astype(int)
        self.role = z["role"].astype(int)
        self.C = (z["logits"].argmax(2) == self.labels[None]).T.astype(np.float32)        # n x M correctness
        self.n, self.M = self.C.shape
        self.R = self.names.index(REF_NAME)
        self.fit, self.cal = np.flatnonzero(self.role == 0), np.flatnonzero(self.role == 1)
        self.cost = load_costs(costs, self.names)
        self.boot = Boot(len(self.cal))
        self.feats, self.ratio = {}, {}
        if feats is not None:
            f = np.load(feats)
            assert (f["labels"] == self.labels).all() and (f["role"] == self.role).all(), "feature rows differ from the bank rows"
            for k in f.files:
                if k.startswith("f_"):
                    self.feats[k[2:]] = f[k].astype(np.float32)
                elif k.startswith("ratio_"):
                    self.ratio[k[6:]] = float(f[k])

    def rel(self, obj, overhead, B=1):
        c = self.cost[obj][B]
        return c / c[self.R] + overhead


def standardise(X, fit):
    mu, sd = X[fit].mean(0), X[fit].std(0) + 1e-6
    return ((X - mu) / sd).astype(np.float32)


# ----------------------------------------------------------------------------------------------- numpy MLP + Adam
class Adam:
    def __init__(s, params, lr, wd=0.0):
        s.p, s.lr, s.wd, s.t = params, lr, wd, 0
        s.m = [np.zeros_like(p) for p in params]
        s.v = [np.zeros_like(p) for p in params]

    def step(s, grads):
        s.t += 1
        for i, (p, g) in enumerate(zip(s.p, grads)):
            if s.wd and p.ndim == 2:
                g = g + s.wd * p
            s.m[i] = 0.9 * s.m[i] + 0.1 * g
            s.v[i] = 0.999 * s.v[i] + 0.001 * g * g
            p -= s.lr * (s.m[i] / (1 - 0.9 ** s.t)) / (np.sqrt(s.v[i] / (1 - 0.999 ** s.t)) + 1e-8)


class MLP:
    def __init__(s, din, dh, dout, rng):
        s.W1 = (rng.standard_normal((din, dh)) * np.sqrt(2.0 / din)).astype(np.float32)
        s.b1 = np.zeros(dh, np.float32)
        s.W2 = (rng.standard_normal((dh, dout)) * np.sqrt(1.0 / dh)).astype(np.float32)
        s.b2 = np.zeros(dout, np.float32)

    @property
    def params(s):
        return [s.W1, s.b1, s.W2, s.b2]

    def forward(s, X):
        s.X, s.H = X, np.maximum(X @ s.W1 + s.b1, 0)
        return s.H @ s.W2 + s.b2

    def backward(s, dO):
        gW2 = s.H.T @ dO
        dH = (dO @ s.W2.T) * (s.H > 0)
        return [s.X.T @ dH, dH.sum(0), gW2, dO.sum(0)]

    def predict(s, X, bs=4096):
        return np.concatenate([s.forward(X[i:i + bs]) for i in range(0, len(X), bs)])


def softmax(z):
    z = z - z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


class SoftmaxCE:
    """targets: int labels"""
    extra: list = []

    def __init__(s, y, K):
        s.y, s.K = y, K

    def lg(s, out, idx):
        q = softmax(out)
        n = len(idx)
        loss = float(-np.log(q[np.arange(n), s.y[idx]] + 1e-9).mean())
        q[np.arange(n), s.y[idx]] -= 1
        return loss, q / n, []

    def loss(s, out, idx):
        return s.lg(out, idx)[0]


class LatentCluster:
    """q = softmax(net(x)) over K clusters, T = sigmoid(theta) K x M; p_m = q @ T; BCE against the observed correctness bits C (n x M)."""

    def __init__(s, C, theta0, balance=0.0):
        s.C, s.theta, s.balance = C, theta0.astype(np.float32).copy(), balance
        s.extra = [s.theta]

    @property
    def T(s):
        return 1 / (1 + np.exp(-s.theta))

    def lg(s, out, idx):
        q, T, c = softmax(out), s.T, s.C[idx]
        p = np.clip(q @ T, 1e-4, 1 - 1e-4)
        n, M = c.shape
        loss = float(-(c * np.log(p) + (1 - c) * np.log(1 - p)).mean())
        gp = (p - c) / (p * (1 - p)) / (n * M)                 # dL/dp
        gq = gp @ T.T                                           # n x K
        if s.balance > 0:                                       # KL(mean q || uniform): keeps every cluster in use
            K = q.shape[1]
            qbar = np.clip(q.mean(0), 1e-8, None)
            loss += float(s.balance * (qbar * np.log(K * qbar)).sum())
            gq = gq + s.balance * (np.log(K * qbar) + 1)[None, :] / n
        gT = q.T @ gp                                           # K x M
        gtheta = gT * T * (1 - T)
        dO = q * (gq - (gq * q).sum(1, keepdims=True))
        return loss, dO, [gtheta.astype(np.float32)]

    def loss(s, out, idx):
        return s.lg(out, idx)[0]


def train_head(X, lobj, din, dout, tr, ho, seed=0, hidden=128, epochs=150, bs=256, lr=2e-3, wd=1e-4, patience=12):
    rng = np.random.default_rng(seed)
    net = MLP(din, hidden, dout, rng)
    opt = Adam(net.params + lobj.extra, lr, wd)
    best, best_state, bad = np.inf, None, 0
    for ep in range(epochs):
        perm = rng.permutation(tr)
        for i in range(0, len(perm), bs):
            idx = perm[i:i + bs]
            out = net.forward(X[idx])
            _, dO, ge = lobj.lg(out, idx)
            opt.step(net.backward(dO) + ge)
        hl = lobj.loss(net.predict(X[ho]), ho)
        if hl < best - 1e-5:
            best, bad = hl, 0
            best_state = ([p.copy() for p in net.params], [p.copy() for p in lobj.extra])
        else:
            bad += 1
            if bad >= patience:
                break
    for p, b in zip(net.params, best_state[0]):
        p[...] = b
    for p, b in zip(lobj.extra, best_state[1]):
        p[...] = b
    return net


def split_fit(fit, seed=0, frac=0.15):
    p = np.random.default_rng(seed).permutation(fit)
    k = int(len(p) * frac)
    return p[k:], p[:k]


# ----------------------------------------------------------------------------------------------- clustering
def kmeans(X, k, seed=0, iters=40, n_init=3):
    best = None
    for s in range(n_init):
        rng = np.random.default_rng(seed + 17 * s)
        cen = [X[rng.integers(len(X))]]
        for _ in range(k - 1):
            d = np.min(((X[:, None, :] - np.array(cen)[None]) ** 2).sum(2), 1)
            cen.append(X[rng.choice(len(X), p=d / d.sum())] if d.sum() > 0 else X[rng.integers(len(X))])
        cen = np.array(cen)
        for _ in range(iters):
            lab = ((X[:, None, :] - cen[None]) ** 2).sum(2).argmin(1)
            new = np.array([X[lab == c].mean(0) if (lab == c).any() else cen[c] for c in range(k)])
            if np.allclose(new, cen):
                break
            cen = new
        lab = ((X[:, None, :] - cen[None]) ** 2).sum(2).argmin(1)
        inertia = float(((X - cen[lab]) ** 2).sum())
        if best is None or inertia < best[0]:
            best = (inertia, cen, lab)
    return best[1], best[2]


def assign(X, cen):
    return ((X[:, None, :] - cen[None]) ** 2).sum(2).argmin(1)


def profile(D, kind):
    if kind == "bits":
        return D.C
    raise ValueError(kind)


def table(D, lab, K, rows):
    """K x M fit accuracy of every model inside each cluster (rows = fit rows with labels lab aligned to rows)."""
    T = np.zeros((K, D.M), np.float32)
    for c in range(K):
        m = lab == c
        T[c] = D.C[rows[m]].mean(0) if m.any() else D.C[rows].mean(0)
    return T


# ----------------------------------------------------------------------------------------------- policies
def choose(E, order, R, d):
    ok = E >= E[:, [R]] - d
    ok[:, R] = True
    return order[ok[:, order].argmax(1)]


def lock_policy(D, E, overhead, objs=("latency", "energy"), rows=None):
    """E: n_cal x M expected correctness. Sweep d, lock per objective. Returns {obj: result dict (plus share_leaving, models)}."""
    rows = D.cal if rows is None else rows
    Cc, yref = D.C[rows], D.C[rows, D.R]
    out = {}
    for obj in objs:
        rel = D.rel(obj, overhead)
        order = np.argsort(rel, kind="stable")
        cache = {}

        def gen():
            for d in DG:
                sel = choose(E, order, D.R, d)
                cache[d] = sel
                yield d, Cc[np.arange(len(sel)), sel], rel[sel], Cc @ (np.bincount(sel, minlength=D.M) / len(sel))

        res = lock(gen(), D.boot, yref, 1.0)
        rm = random_mix(Cc, yref, rel, D.R, D.boot, 1.0)
        res["go"] = bool(go_rule(res, rm))
        res["mix_saving"] = rm["saving"]
        if not res["fallback"]:
            sel = cache[res["knob"]]
            res["share_leaving"] = float(100 * (sel != D.R).mean())
            res["models"] = {D.names[m]: float(100 * (sel == m).mean()) for m in np.unique(sel) if (sel == m).mean() >= 0.01}
        else:
            res["share_leaving"] = 0.0
        res["_cache"] = (cache, res.get("knob"))
        out[obj] = res
    return out


def row_md(arm, res):
    arm = arm.replace("|", " / ")
    if res["fallback"]:
        return f"| {arm} | FALLBACK | 0.00 | 0% | 0.0 | - | - | - |"
    return (f"| {arm} | routed | {res['gap']:+.2f} | {res['share_leaving']:.0f}% | {res['saving']:.1f} | {res['mix_saving']:.1f} | "
            f"{res['lift']:+.2f} [{res['lift_lo']:+.2f}, {res['lift_hi']:+.2f}] | {'GO' if res['go'] else '-'} |")


HDR = ("| arm | lock | cal gap (pp) | share leaving R101 | saving % | best passing random-mix saving % | lift vs same-share mix (pp) | GO |\n"
       "|---|---|---|---|---|---|---|---|\n")


def overhead_for(D, bb, a):
    if bb == "r8":
        return a.r8_cost
    return max(D.ratio.get(bb, a.r8_cost), a.r8_cost)


# ----------------------------------------------------------------------------------------------- arms
def fit_cluster_head(D, X, lab_fit, K, seed):
    tr, ho = split_fit(D.fit, seed)
    y = np.zeros(D.n, int)
    y[D.fit] = lab_fit
    net = train_head(X, SoftmaxCE(y, K), X.shape[1], K, tr, ho, seed)
    return softmax(net.predict(X))


def clusterings(D, ks, seed):
    """Fit-only clusterings of the correctness bits. Returns {name: (K, labels_on_fit, centroids)}."""
    out = {}
    B = D.C[D.fit]
    for k in ks:
        cen, lab = kmeans(B, k, seed)
        out[f"errbin-km{k}"] = (k, lab, cen)
    return out


def stage_soft(D, a, res_all, md):
    ks = a.ks
    cl = clusterings(D, ks, a.seed)
    for bb, X0 in D.feats.items():
        X = standardise(X0, D.fit)
        ov = overhead_for(D, bb, a)
        for name, (K, lab, cen) in cl.items():
            Q = fit_cluster_head(D, X, lab, K, a.seed)
            T = table(D, lab, K, D.fit)
            Qc = Q[D.cal]
            acc = float((Qc.argmax(1) == assign(D.C[D.cal], cen)).mean())
            hard = np.eye(K, dtype=np.float32)[Qc.argmax(1)]
            for pol, W in (("hard", hard), ("soft", Qc)):
                r = lock_policy(D, W @ T, ov)
                for obj, rr in r.items():
                    arm = f"soft|{bb}|{name}|{pol}|{obj}|membership acc {100*acc:.0f}%"
                    md.append(row_md(arm, rr))
                    res_all[arm] = strip(rr)


def stage_hier(D, a, res_all, md):
    fit = D.fit
    for bb, X0 in D.feats.items():
        X = standardise(X0, D.fit)
        ov = overhead_for(D, bb, a)
        for thr in a.easy_thr:
            easy_all = (D.C.sum(1) >= thr)
            tr, ho = split_fit(fit, a.seed)
            y = np.zeros(D.n, int)
            y[fit] = easy_all[fit].astype(int)
            net = train_head(X, SoftmaxCE(y, 2), X.shape[1], 2, tr, ho, a.seed)
            pe = softmax(net.predict(X))[:, 1]
            hard_fit = fit[~easy_all[fit]]
            Te = D.C[fit[easy_all[fit]]].mean(0) if easy_all[fit].any() else D.C[fit].mean(0)
            for k in a.hier_ks:
                cen, lab = kmeans(D.C[hard_fit], k, a.seed)
                K = k
                y2 = np.zeros(D.n, int)
                y2[hard_fit] = lab
                tr2, ho2 = split_fit(hard_fit, a.seed)
                net2 = train_head(X, SoftmaxCE(y2, K), X.shape[1], K, tr2, ho2, a.seed)
                Q = softmax(net2.predict(X))
                Th = table(D, lab, K, hard_fit)
                pc = pe[D.cal][:, None]
                Eh = Q[D.cal] @ Th
                E_soft = pc * Te[None] + (1 - pc) * Eh
                for pol, E in (("soft", E_soft),):
                    r = lock_policy(D, E, ov)
                    for obj, rr in r.items():
                        arm = f"hier|{bb}|easy>={thr}of{D.M}|hard-km{k}|{pol}|{obj}"
                        md.append(row_md(arm, rr))
                        res_all[arm] = strip(rr)
                # hard two-stage: gate on p_easy >= tau, easy -> cheapest model within d on easy table, else argmax hard cluster
                Th_hard = np.eye(K, dtype=np.float32)[Q[D.cal].argmax(1)] @ Th
                for obj in ("latency", "energy"):
                    rel = D.rel(obj, ov)
                    order = np.argsort(rel, kind="stable")
                    Cc, yref = D.C[D.cal], D.C[D.cal, D.R]
                    cache = {}

                    def gen():
                        for tau in (0.5, 0.6, 0.7, 0.8, 0.9, 0.95):
                            gate = pc[:, 0] >= tau
                            for d in DG[::3]:
                                sel = np.where(gate, choose(np.tile(Te, (len(Cc), 1)), order, D.R, d), choose(Th_hard, order, D.R, d))
                                cache[(tau, d)] = sel
                                yield (tau, d), Cc[np.arange(len(sel)), sel], rel[sel], Cc @ (np.bincount(sel, minlength=D.M) / len(sel))
                    rr = lock(gen(), D.boot, yref, 1.0)
                    rm = random_mix(Cc, yref, rel, D.R, D.boot, 1.0)
                    rr["go"] = bool(go_rule(rr, rm)); rr["mix_saving"] = rm["saving"]
                    rr["share_leaving"] = 0.0 if rr["fallback"] else float(100 * (cache[rr["knob"]] != D.R).mean())
                    arm = f"hier|{bb}|easy>={thr}of{D.M}|hard-km{k}|gated-hard|{obj}"
                    md.append(row_md(arm, rr))
                    res_all[arm] = strip(rr)


def stage_deep(D, a, res_all, md):
    for bb, X0 in D.feats.items():
        X = standardise(X0, D.fit)
        ov = overhead_for(D, bb, a)
        for K in a.deep_ks:
            cen, lab = kmeans(D.C[D.fit], K, a.seed)
            theta0 = np.log(np.clip(table(D, lab, K, D.fit), 0.02, 0.98) / (1 - np.clip(table(D, lab, K, D.fit), 0.02, 0.98)))
            tr, ho = split_fit(D.fit, a.seed)
            inits = {"kmeans-init": theta0, "random-init": np.random.default_rng(a.seed).standard_normal((K, D.M)) * 0.5 + 1.0}
            for init, bal in [(i, b) for i in a.inits for b in a.balance]:
                th = inits[init]
                lc = LatentCluster(D.C, th, balance=bal)
                net = train_head(X, lc, X.shape[1], K, tr, ho, a.seed, epochs=250)
                Q = softmax(net.predict(X))
                T = lc.T
                use = np.bincount(Q[D.fit].argmax(1), minlength=K)
                for pol, W in (("hard", np.eye(K, dtype=np.float32)[Q[D.cal].argmax(1)]), ("soft", Q[D.cal])):
                    r = lock_policy(D, W @ T, ov)
                    for obj, rr in r.items():
                        arm = f"deep|{bb}|latent-K{K}|{init}|bal{bal:g}|{pol}|{obj}|clusters used {int((use > 0.01 * len(D.fit)).sum())}/{K}"
                        md.append(row_md(arm, rr))
                        res_all[arm] = strip(rr)


def stage_kselect(D, a, res_all, md):
    """Choose k by 5-fold cross-fit saving on the fit rows (soft policy, dev gap >= -0.5 pp, no calibration), then lock only the chosen one."""
    folds = np.array_split(np.random.default_rng(a.seed).permutation(D.fit), 5)
    for bb, X0 in D.feats.items():
        X = standardise(X0, D.fit)
        ov = overhead_for(D, bb, a)
        rel = D.rel("latency", ov)
        order = np.argsort(rel, kind="stable")
        score = {}
        for k in a.kselect_ks:
            oof = np.zeros((D.n, D.M), np.float32)
            for f in range(5):
                te = folds[f]
                trn = np.concatenate([folds[g] for g in range(5) if g != f])
                cen, lab = kmeans(D.C[trn], k, a.seed)
                tr, ho = split_fit(trn, a.seed)
                y = np.zeros(D.n, int)
                y[trn] = lab
                net = train_head(X, SoftmaxCE(y, k), X.shape[1], k, tr, ho, a.seed, epochs=80)
                oof[te] = softmax(net.predict(X[te])) @ table(D, lab, k, trn)
            best = 0.0
            for d in DG:
                sel = choose(oof[D.fit], order, D.R, d)
                gap = 100 * (D.C[D.fit][np.arange(len(D.fit)), sel] - D.C[D.fit, D.R]).mean()
                if gap >= -0.5:
                    best = max(best, 100 * (1 - rel[sel].mean()))
            score[k] = best
        kbest = max(score, key=score.get)
        print(f"kselect[{bb}] cross-fit saving by k:", {k: round(v, 1) for k, v in score.items()}, "-> k =", kbest, flush=True)
        cen, lab = kmeans(D.C[D.fit], kbest, a.seed)
        Q = fit_cluster_head(D, X, lab, kbest, a.seed)
        T = table(D, lab, kbest, D.fit)
        r = lock_policy(D, Q[D.cal] @ T, ov)
        for obj, rr in r.items():
            arm = f"kselect|{bb}|chosen k={kbest} (cross-fit saving {score[kbest]:.1f}%)|soft|{obj}"
            md.append(row_md(arm, rr))
            res_all[arm] = strip(rr)
        res_all[f"kselect|{bb}|scores"] = {str(k): v for k, v in score.items()}


def stage_ens(D, a, res_all, md):
    """Seed ensemble of the latent-cluster router: average the expected correctness (q @ T) of the members, then the usual soft choice and lock.
    Members: one per (balance weight, training seed). Cluster fit, head training and early stopping use the fit rows only. The trained members are saved
    so a later locked follow-up can apply them to other rows without retraining."""
    bb = "r8" if "r8" in D.feats else next(iter(D.feats))
    X0 = D.feats[bb]
    mu, sdv = X0[D.fit].mean(0), X0[D.fit].std(0) + 1e-6
    X = standardise(X0, D.fit)
    ov = overhead_for(D, bb, a)
    K = a.deep_ks[0]
    E, saved = {}, {"mu": mu, "sd": sdv, "names": np.array(D.names)}
    for bal in a.ens_balance:
        for sd_ in a.seeds:
            cen, lab = kmeans(D.C[D.fit], K, sd_)
            T0 = np.clip(table(D, lab, K, D.fit), 0.02, 0.98)
            tr, ho = split_fit(D.fit, sd_)
            lc = LatentCluster(D.C, np.log(T0 / (1 - T0)), balance=bal)
            net = train_head(X, lc, X.shape[1], K, tr, ho, sd_, epochs=250)
            Q = softmax(net.predict(X))
            E[(bal, sd_)] = Q[D.cal] @ lc.T
            for nm, arr in zip(("W1", "b1", "W2", "b2"), net.params):
                saved[f"{nm}_{bal:g}_{sd_}"] = arr
            saved[f"theta_{bal:g}_{sd_}"] = lc.theta
            used = int((np.bincount(Q[D.fit].argmax(1), minlength=K) > 0.01 * len(D.fit)).sum())
            for obj, rr in lock_policy(D, E[(bal, sd_)], ov).items():
                arm = f"ens|{bb}|member K{K} bal{bal:g} seed{sd_}|{obj}|clusters used {used}/{K}"
                md.append(row_md(arm, rr))
                res_all[arm] = strip(rr)
    groups = {f"bal{b:g} x {len(a.seeds)} seeds": [E[(b, s_)] for s_ in a.seeds] for b in a.ens_balance}
    groups[f"all balances x {len(a.seeds)} seeds"] = [e for v in E.values() for e in [v]]
    for name, lst in groups.items():
        Eavg = np.mean(lst, 0)
        for obj, rr in lock_policy(D, Eavg, ov).items():
            arm = f"ENSEMBLE|{bb}|K{K}|{name}|{obj}"
            md.append(row_md(arm, rr))
            res_all[arm] = strip(rr)
    np.savez(a.out / "members.npz", **saved)


# ----------------------------------------------------------------------------------------------- policy tree ("split only when it changes the route")
def _pick(sum_d, sum_d2, n, order, R, d, z):
    """Cheapest expert (in `order`) whose paired gap to R101 on these rows is safe: mean - z*se >= -d. R101 is always safe. Arrays: (..., M)."""
    n = np.maximum(n, 1)[..., None]
    mean = sum_d / n
    var = np.maximum(sum_d2 / n - mean ** 2, 0)
    safe = mean - z * np.sqrt(var / n) >= -d
    safe[..., R] = True
    return order[safe[..., order].argmax(-1)]


def grow_tree(Xg, Dg, Xv, Dv, rel, order, R, d, z, min_leaf, max_depth, nq=9, tries=5):
    """Grow on one fold, accept a split only if it also saves cost and keeps its children safe on the other fold.
    Dg, Dv: per-row paired outcome C[:, m] - C[:, R]. Returns a nested dict (leaf: {'expert': m}; split: feat, thr, left, right)."""
    F, M = Xg.shape[1], Dg.shape[1]

    def stats(D):
        return D.sum(0), (D ** 2).sum(0), len(D)

    diag = {"cands": 0, "val_reject": 0, "small": 0}

    def safe_on(e, vv):
        sd_, sd2, n = stats(Dv[vv])
        mean = sd_[e] / n
        se = np.sqrt(max(sd2[e] / n - mean ** 2, 0) / n)
        return (e == R) or (mean - z * se >= -d)

    def build(ig, iv, depth, expert):
        if len(ig) >= min_leaf and len(iv) >= max(10, min_leaf // 2):
            # route change without a split: the node's own cheapest safe expert, kept only if it also holds on the other fold
            sg, sg2, ng = stats(Dg[ig])
            e0 = int(_pick(sg, sg2, np.array(ng), order, R, d, z))
            if rel[e0] < rel[expert] - 1e-12 and safe_on(e0, iv):
                expert = e0
        node = {"expert": int(expert), "n_grow": int(len(ig)), "n_val": int(len(iv))}
        if depth >= max_depth or len(ig) < 2 * min_leaf or len(iv) < min_leaf:
            diag["small"] += 1
            return node
        D = Dg[ig]
        cands = []
        for f in range(F):
            o = np.argsort(Xg[ig, f], kind="stable")
            cs, cs2 = np.cumsum(D[o], 0), np.cumsum(D[o] ** 2, 0)
            n = len(o)
            ks = np.unique((np.arange(1, nq + 1) / (nq + 1) * n).astype(int))
            ks = ks[(ks >= min_leaf) & (ks <= n - min_leaf)]
            if len(ks) == 0:
                continue
            tot, tot2 = cs[-1], cs2[-1]
            lsum, lsum2 = cs[ks - 1], cs2[ks - 1]
            el = _pick(lsum, lsum2, ks, order, R, d, z)
            er = _pick(tot - lsum, tot2 - lsum2, n - ks, order, R, d, z)
            gain = ks * (rel[expert] - rel[el]) + (n - ks) * (rel[expert] - rel[er])
            xs = Xg[ig, f][o]
            for j in np.argsort(-gain)[:tries]:
                if gain[j] > 1e-9 and el[j] != er[j]:
                    cands.append((float(gain[j]), f, float((xs[ks[j] - 1] + xs[ks[j]]) / 2), int(el[j]), int(er[j])))
        cands.sort(reverse=True)
        diag["cands"] += len(cands)
        for gain, f, thr, el, er in cands[:tries]:
            lg, lv = ig[Xg[ig, f] <= thr], iv[Xv[iv, f] <= thr]
            rg, rv = ig[Xg[ig, f] > thr], iv[Xv[iv, f] > thr]
            if min(len(lv), len(rv)) < max(10, min_leaf // 2):
                continue
            ok, vgain = True, 0.0
            for e, vv in ((el, lv), (er, rv)):
                sd_, sd2, n = stats(Dv[vv])
                mean = sd_[e] / n
                se = np.sqrt(max(sd2[e] / n - mean ** 2, 0) / n)
                ok &= (e == R) or (mean - z * se >= -d)
                vgain += n * (rel[expert] - rel[e])
            if ok and vgain > 0:
                node.update(feat=int(f), thr=thr, left=build(lg, lv, depth + 1, el), right=build(rg, rv, depth + 1, er))
                return node
            diag["val_reject"] += 1
        return node

    tree = build(np.arange(len(Xg)), np.arange(len(Xv)), 0, R)
    tree["diag"] = diag
    return tree


def tree_predict(node, X):
    sel = np.empty(len(X), int)

    def rec(nd, idx):
        if "feat" not in nd:
            sel[idx] = nd["expert"]
            return
        m = X[idx, nd["feat"]] <= nd["thr"]
        rec(nd["left"], idx[m])
        rec(nd["right"], idx[~m])

    rec(node, np.arange(len(X)))
    return sel


def tree_leaves(node):
    return 1 if "feat" not in node else tree_leaves(node["left"]) + tree_leaves(node["right"])


def lock_from_sels(D, sels, overhead, objs=("latency", "energy")):
    """sels: {knob: model index per calibration row}. Same lock / random-mix / GO rule as lock_policy."""
    Cc, yref = D.C[D.cal], D.C[D.cal, D.R]
    out = {}
    for obj in objs:
        rel = D.rel(obj, overhead)

        def gen():
            for k, sel in sels.items():
                yield k, Cc[np.arange(len(sel)), sel], rel[sel], Cc @ (np.bincount(sel, minlength=D.M) / len(sel))

        res = lock(gen(), D.boot, yref, 1.0)
        rm = random_mix(Cc, yref, rel, D.R, D.boot, 1.0)
        res["go"] = bool(go_rule(res, rm))
        res["mix_saving"] = rm["saving"]
        if not res["fallback"]:
            sel = sels[res["knob"]]
            res["share_leaving"] = float(100 * (sel != D.R).mean())
            res["models"] = {D.names[m]: float(100 * (sel == m).mean()) for m in np.unique(sel) if (sel == m).mean() >= 0.01}
        else:
            res["share_leaving"] = 0.0
        out[obj] = res
    return out


def stage_tree(D, a, res_all, md):
    bb = "r8" if "r8" in D.feats else next(iter(D.feats))
    X = standardise(D.feats[bb], D.fit)
    ov = overhead_for(D, bb, a)
    Dall = D.C - D.C[:, [D.R]]
    ds = np.geomspace(0.002, 0.2, a.tree_nd)
    summary = {obj: [] for obj in ("latency", "energy")}
    diag_lines = []
    for sd_ in a.seeds:
        rng = np.random.default_rng(sd_)
        perm = rng.permutation(D.fit)
        g, v = perm[:len(perm) // 2], perm[len(perm) // 2:]
        for obj in ("latency", "energy"):
            rel = D.rel(obj, ov)
            order = np.argsort(rel, kind="stable")
            sels, trees = {}, {}
            for d in ds:
                tr_ = grow_tree(X[g], Dall[g], X[v], Dall[v], rel, order, D.R, d, a.tree_z, a.min_leaf, a.max_depth)
                sels[round(float(d), 5)] = tree_predict(tr_, X[D.cal])
                trees[round(float(d), 5)] = tr_
                diag_lines.append(f"  seed{sd_} {obj} d={d:.3f}: leaves {tree_leaves(tr_)}, root expert {D.names[tr_['expert']]}, "
                                  f"split candidates {tr_['diag']['cands']}, rejected on the other fold {tr_['diag']['val_reject']}")
            rr = lock_from_sels(D, sels, ov, objs=(obj,))[obj]
            if not rr["fallback"]:
                rr["tree"] = trees[rr["knob"]]
                rr["leaves"] = tree_leaves(trees[rr["knob"]])
            arm = f"tree|{bb}|seed{sd_}|{obj}|leaves {rr.get('leaves', 1)}|depth<={a.max_depth}, min leaf {a.min_leaf}, z {a.tree_z:g}"
            md.append(row_md(arm, rr))
            res_all[arm] = strip(rr)
            summary[obj].append(rr)
    lines = []
    for obj, rs in summary.items():
        rt = [r for r in rs if not r["fallback"]]
        sv = [r["saving"] for r in rt]
        lines.append(f"- tree {obj}: {len(rt)} of {len(rs)} seeds route, {sum(r['go'] for r in rt)} are GO; "
                     f"median saving of routed seeds {np.median(sv) if sv else 0:.1f}%, best random-mix saving {np.mean([r['mix_saving'] for r in rs]):.1f}%")
    md.append("\n" + "\n".join(lines) + "\n")
    md.append("\n<details>tree diagnostics (grow fold / other fold)\n" + "\n".join(diag_lines) + "\n</details>\n")
    # comparison arms in the same run: 20 official superclasses and the 8-cluster error-pattern router (soft membership, ResNet8x2 head)
    if a.cifar and a.split:
        import pickle
        sp = json.loads(Path(a.split).read_text())
        idx = np.concatenate([np.asarray(sp["indices"][r]) for r in CIFAR_ORDER])
        dd = pickle.load(open(Path(a.cifar) / "cifar-100-python" / "train", "rb"), encoding="latin1")
        coarse = np.asarray(dd["coarse_labels"])[idx]
        assert (np.asarray(dd["fine_labels"])[idx] == D.labels).all()
        labs = {"superclass20": (20, coarse[D.fit])}
        cen, lab = kmeans(D.C[D.fit], 8, a.seed)
        labs["errbin-km8"] = (8, lab)
        for name, (K, lf) in labs.items():
            Q = fit_cluster_head(D, X, lf, K, a.seed)
            T = table(D, lf, K, D.fit)
            for obj, rr in lock_policy(D, Q[D.cal] @ T, ov).items():
                arm = f"baseline|{bb}|{name}|soft|{obj}"
                md.append(row_md(arm, rr))
                res_all[arm] = strip(rr)


def stage_feats_test(a):
    """ResNet8x2 trunk features for the official CIFAR-100 test images (10k, official order). Run only for the locked follow-up."""
    import pickle
    import torch
    sys.path.insert(0, str(Path(a.repo)))
    d = pickle.load(open(Path(a.cifar) / "cifar-100-python" / "test", "rb"), encoding="latin1")
    X = np.asarray(d["data"], np.uint8).reshape(-1, 3, 32, 32)
    labels = np.asarray(d["fine_labels"]).astype(int)
    dev = torch.device("cuda")
    from hpc.a40_routers2 import router_net
    from hpc.scratch_recipes import make_plan
    plan = make_plan()
    rmu = torch.tensor(plan["normalization_mean"], device=dev).view(1, 3, 1, 1)
    rsd = torch.tensor(plan["normalization_std"], device=dev).view(1, 3, 1, 1)
    net = router_net().to(dev).eval()
    net.load_state_dict(torch.load(a.router_ckpt, map_location="cpu", weights_only=False)["state"], strict=True)
    t32, outs = torch.from_numpy(X), []
    with torch.no_grad():
        for i in range(0, len(t32), 250):
            outs.append(net.features((t32[i:i + 250].to(dev).float() / 255 - rmu) / rsd).float().cpu().numpy())
    a.out.mkdir(parents=True, exist_ok=True)
    np.savez(a.out / "feats_test.npz", f_r8=np.concatenate(outs).astype(np.float32), labels=labels)
    print("wrote", a.out / "feats_test.npz", len(labels))


def stage_followup(D, a):
    """ONE locked follow-up of the seed ensemble on the official test (seen before, not blind). Nothing is refitted or retuned:
    members, standardisation and the tolerance d come from the calibration run (members.npz, results.json)."""
    import io
    import zipfile
    mem = np.load(a.members)
    lock_all = json.loads(Path(a.lock_json).read_text())
    ft = np.load(a.test_feats)
    Xt = ((ft["f_r8"] - mem["mu"]) / mem["sd"]).astype(np.float32)
    with zipfile.ZipFile(a.test_zip) as zf:
        preds, labels, archs = [], None, []
        for nm in sorted(zf.namelist()):
            z = np.load(io.BytesIO(zf.read(nm)), allow_pickle=True)
            archs.append(str(z["arch"]))
            preds.append(z["pred"].astype(int))
            labels = z["labels"].astype(int)
    assert len(archs) == D.M, (len(archs), D.M)
    norm = lambda x: x.split(".")[0]
    if [norm(x) for x in archs] != [norm(x) for x in D.names]:
        print("WARNING: model names differ between the zip and the bank (matched by position, bank12 order):\n  zip :", archs, "\n  bank:", D.names, flush=True)
    assert (labels == ft["labels"].astype(int)).all(), "test feature rows do not match the test predictions"
    Ct = np.stack([p == labels for p in preds], 1).astype(np.float32)
    n = len(labels)
    boot = Boot(n)
    ov = a.r8_cost
    members = [(f"{a.follow_bal:g}", s_) for s_ in a.seeds]
    E = []
    for b, s_ in members:
        H = np.maximum(Xt @ mem[f"W1_{b}_{s_}"] + mem[f"b1_{b}_{s_}"], 0)
        Q = softmax(H @ mem[f"W2_{b}_{s_}"] + mem[f"b2_{b}_{s_}"])
        E.append(Q @ (1 / (1 + np.exp(-mem[f"theta_{b}_{s_}"]))))
    E = np.mean(E, 0)
    K = a.deep_ks[0]
    out, lines = {}, []
    lines.append(f"Test follow-up of the weight-{a.follow_bal:g} seed ensemble (post-hoc choice, declared before the test), K={K}, seeds {list(a.seeds)}. "
                 f"The official test set was seen in earlier work; nothing was refitted or retuned.\n")
    lines.append("Fixed models on the test: " + ", ".join(f"{D.names[m]} {100*Ct[:, m].mean():.2f}" for m in range(D.M)) + "\n")
    lines.append("| objective | lock on calibration | test acc R101 | test acc router | test gap (pp) [95% CI] | share leaving R101 | models | saving after router cost | best passing random-mix saving (test) | lift vs same-share mix (pp) | rule |")
    lines.append("|---|---|---|---|---|---|---|---|---|---|---|")
    for obj in ("latency", "energy"):
        key = f"ENSEMBLE|r8|K{K}|bal{a.follow_bal:g} x {len(a.seeds)} seeds|{obj}"
        L = lock_all[key]
        if L["fallback"]:
            lines.append(f"| {obj} | FALLBACK on calibration | {100*Ct[:, D.R].mean():.2f} | (R101) | 0 | 0% | resnet101 | 0 | | | fallback |")
            continue
        rel = D.rel(obj, ov)
        order = np.argsort(rel, kind="stable")
        sel = choose(E, order, D.R, L["knob"])
        r = Ct[np.arange(n), sel]
        gap, lo, hi = boot.ci(r - Ct[:, D.R])
        shares = np.bincount(sel, minlength=D.M) / n
        saving = 100 * (1 - float(rel[sel].mean()))
        mix = Ct @ shares
        lift, llo, lhi = boot.ci(r - mix)
        rm = random_mix(Ct, Ct[:, D.R], rel, D.R, boot, 1.0)
        models = ", ".join(f"{D.names[m]} {100*shares[m]:.0f}%" for m in np.argsort(-shares) if shares[m] >= 0.01)
        rule = ("PASS: within 1 pp and saving beats the random mix" if gap >= -1.0 and saving > rm["saving"] else
                "FAIL: " + ("misses the 1 pp budget" if gap < -1.0 else "saving does not beat the random mix"))
        lines.append(f"| {obj} | knob d={L['knob']:.4f}, cal gap {L['gap']:+.2f} pp, cal saving {L['saving']:.1f}% | {100*Ct[:, D.R].mean():.2f} | {100*r.mean():.2f} | "
                     f"{gap:+.2f} [{lo:+.2f}, {hi:+.2f}] | {100*(sel != D.R).mean():.0f}% | {models} | {saving:.1f}% | {rm['saving']:.1f}% | "
                     f"{lift:+.2f} [{llo:+.2f}, {lhi:+.2f}] | {rule} |")
        out[obj] = dict(gap=gap, gap_lo=lo, gap_hi=hi, saving=saving, mix_saving=rm["saving"], lift=lift, share_leaving=float(100 * (sel != D.R).mean()), rule=rule)
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "followup.md").write_text("# Locked test follow-up\n\n" + "\n".join(lines) + "\n")
    (a.out / "followup.json").write_text(json.dumps(out, indent=1))
    print("\n".join(lines))


def simulate_queue(sel, order_seed, B, wait_max, cost_ms, ref_ms, router_ms, R):
    """One pass of the calibration stream (arrival order shuffled). Per-model queues flush at B or when the oldest image has waited wait_max ticks.
    A flush of n images runs at the smallest cost-table batch b >= n (padded), costing cost_ms[b][model] * b in total."""
    n = len(sel)
    perm = np.random.default_rng(order_seed).permutation(n)
    queues = {}
    waits, total, partial, flushes = [], 0.0, 0, 0
    avail = sorted(cost_ms)

    def flush(m, t):
        nonlocal total, partial, flushes
        items = queues.pop(m)
        nb = len(items)
        b = next(x for x in avail if x >= nb)
        total += cost_ms[b][m] * b
        flushes += 1
        partial += int(nb < B)
        waits.extend(t - ts for ts in items)

    for t, i in enumerate(perm):
        m = int(sel[i])
        queues.setdefault(m, []).append(t)
        if len(queues[m]) >= B:
            flush(m, t)
        for mm in [mm for mm, q in queues.items() if t - q[0] >= wait_max]:
            flush(mm, t)
    for m in list(queues):
        flush(m, n)
    ref_total = n * ref_ms
    return dict(total=total + n * router_ms, ref_b1=ref_total, mean_wait=float(np.mean(waits)), p95_wait=float(np.percentile(waits, 95)),
                partial_flush_share=partial / max(flushes, 1))


def stage_batch(D, a, res_all, md):
    """Cluster-then-batch for the best soft arm (r8 features, errbin clusters chosen by the lowest-k lock, latency objective)."""
    bb = "r8" if "r8" in D.feats else next(iter(D.feats))
    X = standardise(D.feats[bb], D.fit)
    ov = overhead_for(D, bb, a)
    rel = D.rel("latency", ov)
    cost_ms = {B: dict(enumerate(D.cost["latency"][B])) for B in D.cost["latency"]}
    ref1 = D.cost["latency"][1][D.R]
    lines = ["| clusters | B | max wait (ticks) | lock saving at B1 % | saving vs R101 at B1 % | saving vs R101 at same B % | mean wait | p95 wait | partial flushes |", "|---|---|---|---|---|---|---|---|---|"]
    for k in a.batch_ks:
        cen, lab = kmeans(D.C[D.fit], k, a.seed)
        Q = fit_cluster_head(D, X, lab, k, a.seed)
        T = table(D, lab, k, D.fit)
        r = lock_policy(D, Q[D.cal] @ T, ov, objs=("latency",))["latency"]
        if r["fallback"]:
            lines.append(f"| errbin-km{k} soft | - | - | FALLBACK | - | - | - | - | - |")
            continue
        cache, knob = r["_cache"]
        sel = cache[knob]
        for B in a.batch_sizes:
            if B not in D.cost["latency"]:
                continue
            for W in a.waits:
                sims = [simulate_queue(sel, s, B, W, cost_ms, ref1, ov * ref1, D.R) for s in range(5)]
                tot = np.mean([s["total"] for s in sims])
                n = len(sel)
                vs_b1 = 100 * (1 - tot / (n * ref1))
                vs_bB = 100 * (1 - tot / (n * D.cost["latency"][B][D.R]))
                lines.append(f"| errbin-km{k} soft | {B} | {W} | {r['saving']:.1f} | {vs_b1:.1f} | {vs_bB:.1f} | {np.mean([s['mean_wait'] for s in sims]):.0f} | "
                             f"{np.mean([s['p95_wait'] for s in sims]):.0f} | {100*np.mean([s['partial_flush_share'] for s in sims]):.0f}% |")
                res_all[f"batch|errbin-km{k}|B{B}|W{W}"] = dict(vs_b1=vs_b1, vs_same_b=vs_bB, mean_wait=float(np.mean([s["mean_wait"] for s in sims])))
    md.append("\n### Cluster-then-batch simulation (calibration rows as one shuffled stream, 5 arrival orders; router charged per image)\n\n" + "\n".join(lines) + "\n")


def strip(r):
    return {k: v for k, v in r.items() if not k.startswith("_")}


# ----------------------------------------------------------------------------------------------- feature extraction (GPU)
def stage_feats(a):
    import pickle
    import time
    import torch
    import torch.nn.functional as F
    sys.path.insert(0, str(Path(a.repo)))
    z = np.load(a.bank)
    labels, role = z["labels"].astype(int), z["role"].astype(int)
    sp = json.loads(Path(a.split).read_text())
    idx = np.concatenate([np.asarray(sp["indices"][r]) for r in CIFAR_ORDER])
    d = pickle.load(open(Path(a.cifar) / "cifar-100-python" / "train", "rb"), encoding="latin1")
    X = np.asarray(d["data"], np.uint8).reshape(-1, 3, 32, 32)[idx]
    fine = np.asarray(d["fine_labels"])[idx]
    assert (fine == labels).all(), "split rows do not match the bank rows"
    dev = torch.device("cuda")
    out = dict(labels=labels, role=role)
    t32 = torch.from_numpy(X)

    def run(model, prep, bs=250):
        outs = []
        with torch.no_grad():
            for i in range(0, len(t32), bs):
                outs.append(model(prep(t32[i:i + bs].to(dev).float() / 255)).float().cpu().numpy())
        return np.concatenate(outs)

    def eager_ms(model, prep, one):
        x = prep(one)
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
            for _ in range(20):
                model(x)
            torch.cuda.synchronize()
            t0 = time.time()
            for _ in range(200):
                model(x)
            torch.cuda.synchronize()
        return (time.time() - t0) / 200 * 1e3

    from torchvision.models import resnet101
    one = torch.rand(1, 3, 32, 32, device=dev)
    mu = torch.tensor([0.485, 0.456, 0.406], device=dev).view(1, 3, 1, 1)
    sd = torch.tensor([0.229, 0.224, 0.225], device=dev).view(1, 3, 1, 1)
    r101 = resnet101().to(dev).eval().half()
    ref_ms = eager_ms(r101, lambda x: ((F.interpolate(x, size=128, mode="bilinear", align_corners=False) - mu) / sd).half(), one)
    print(f"eager fp16 B1 ResNet101@128: {ref_ms:.3f} ms (timing reference for the ViT router cost ratios)", flush=True)
    # r8
    from hpc.a40_routers2 import router_net
    from hpc.scratch_recipes import make_plan
    plan = make_plan()
    rmu = torch.tensor(plan["normalization_mean"], device=dev).view(1, 3, 1, 1)
    rsd = torch.tensor(plan["normalization_std"], device=dev).view(1, 3, 1, 1)
    net = router_net().to(dev).eval()
    net.load_state_dict(torch.load(a.router_ckpt, map_location="cpu", weights_only=False)["state"], strict=True)
    out["f_r8"] = run(net.features, lambda x: (x - rmu) / rsd)
    print("r8", out["f_r8"].shape, flush=True)
    for key, tag in (("dino", "vit_small_patch16_224.dino"), ("clip", "vit_base_patch16_clip_224.openai")):
        if key not in a.backbones:
            continue
        try:
            import timm
            m = timm.create_model(tag, pretrained=True, num_classes=0).to(dev).eval()
            cfg = timm.data.resolve_data_config({}, model=m)
            bm = torch.tensor(cfg["mean"], device=dev).view(1, 3, 1, 1)
            bs_ = torch.tensor(cfg["std"], device=dev).view(1, 3, 1, 1)
            prep = lambda x, bm=bm, bs_=bs_: (F.interpolate(x, size=224, mode="bilinear", align_corners=False) - bm) / bs_
            out[f"f_{key}"] = run(m, prep)
            mh = m.half()
            out[f"ratio_{key}"] = np.float64(eager_ms(mh, lambda x: prep(x).half(), one) / ref_ms)
            print(key, out[f"f_{key}"].shape, "cost ratio to R101 (eager fp16, B1):", float(out[f"ratio_{key}"]), flush=True)
        except Exception as e:  # keep the other backbones if one download or build fails
            print(f"SKIPPED {key}: {type(e).__name__}: {e}", flush=True)
    a.out.mkdir(parents=True, exist_ok=True)
    np.savez(a.out / "feats.npz", **out)
    print("wrote", a.out / "feats.npz")


# ----------------------------------------------------------------------------------------------- main
def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=["feats", "soft", "hier", "deep", "kselect", "batch", "ens", "tree", "followup", "all"])
    p.add_argument("--bank", type=Path, required=True)
    p.add_argument("--costs", type=Path)
    p.add_argument("--feats", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--repo", type=Path)
    p.add_argument("--split", type=Path)
    p.add_argument("--cifar", type=Path)
    p.add_argument("--router-ckpt", type=Path)
    p.add_argument("--backbones", nargs="+", default=["dino", "clip"])
    p.add_argument("--use", nargs="+", default=None, help="feature sets to use (default: all in the features file)")
    p.add_argument("--r8-cost", type=float, default=0.14)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--ks", type=int, nargs="+", default=[5, 8, 12])
    p.add_argument("--easy-thr", type=int, nargs="+", default=[11, 12])
    p.add_argument("--hier-ks", type=int, nargs="+", default=[3, 5])
    p.add_argument("--deep-ks", type=int, nargs="+", default=[8, 12])
    p.add_argument("--balance", type=float, nargs="+", default=[0.0], help="cluster-usage penalty weights for the latent-cluster model")
    p.add_argument("--inits", nargs="+", default=["kmeans-init", "random-init"], choices=["kmeans-init", "random-init"])
    p.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44, 45, 46], help="training seeds of the ensemble members")
    p.add_argument("--ens-balance", type=float, nargs="+", default=[0.05, 0.1, 0.2])
    p.add_argument("--tree-nd", type=int, default=12, help="number of leaf-tolerance knobs d (geometric 0.002 to 0.2)")
    p.add_argument("--tree-z", type=float, default=1.0, help="a leaf expert must be safe at mean - z*se (little evidence keeps R101)")
    p.add_argument("--min-leaf", type=int, default=100)
    p.add_argument("--max-depth", type=int, default=4)
    p.add_argument("--test", action="store_true", help="feats: extract ResNet8x2 features of the official test images instead (locked follow-up only)")
    p.add_argument("--members", type=Path)
    p.add_argument("--lock-json", type=Path)
    p.add_argument("--test-feats", type=Path)
    p.add_argument("--test-zip", type=Path)
    p.add_argument("--follow-bal", type=float, default=0.1)
    p.add_argument("--kselect-ks", type=int, nargs="+", default=[3, 4, 5, 6, 8, 10, 12, 16])
    p.add_argument("--batch-ks", type=int, nargs="+", default=[5, 8])
    p.add_argument("--batch-sizes", type=int, nargs="+", default=[8, 16, 32, 64])
    p.add_argument("--waits", type=int, nargs="+", default=[64, 256])
    a = p.parse_args(argv)
    if a.stage == "feats":
        return stage_feats_test(a) if a.test else stage_feats(a)
    D = Data(a.bank, a.costs, a.feats)
    if a.use:
        D.feats = {k: v for k, v in D.feats.items() if k in a.use}
    print("bank:", D.names, "| fit", len(D.fit), "cal", len(D.cal), "| feature sets:", {k: v.shape[1] for k, v in D.feats.items()},
          "| router cost ratios:", {k: round(overhead_for(D, k, a), 3) for k in D.feats}, flush=True)
    print(f"cal accuracy R101 {100*D.C[D.cal, D.R].mean():.2f}%; fit accuracy {100*D.C[D.fit, D.R].mean():.2f}%", flush=True)
    if a.stage == "followup":
        return stage_followup(D, a)
    stages = ["soft", "hier", "deep", "kselect", "batch"] if a.stage == "all" else [a.stage]
    res_all, md_all = {}, {}
    a.out.mkdir(parents=True, exist_ok=True)
    for st in stages:
        md = []
        dict(soft=stage_soft, hier=stage_hier, deep=stage_deep, kselect=stage_kselect, batch=stage_batch, ens=stage_ens, tree=stage_tree)[st](D, a, res_all, md)
        md_all[st] = md
        rows = [m for m in md if m.startswith("|")]
        body = (HDR + "\n".join(rows) + "\n" if rows else "") + "\n".join(m for m in md if not m.startswith("|"))
        (a.out / f"{st}.md").write_text(f"# {st}\n\nCalibration 2k lock, fit on development 8k; the official test is not opened. FALLBACK = fixed ResNet101, not a routing win.\n\n{body}\n")
        print(f"\n## {st}\n{body}", flush=True)
    (a.out / "results.json").write_text(json.dumps(res_all, indent=1))


if __name__ == "__main__":
    main()
