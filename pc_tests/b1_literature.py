"""B1 (batch size 1, per-image) routers inspired by the literature, 9-model bank, PC cost model (RTX 2060 cost table).

Three experiments on the saved ResNet8x2 (128-d) and TinyCNN-pre40k (48-d) features + max softmax (frozen; only an MLP
trunk in -> 128 -> 32 and a head are trained, exactly as metric_embedding_routers.py). CPU only (the MLPs are tiny).

Protocol (routers_v2.py, B1): fit on development 8k (15% early-stopping holdout inside the fit set; training seeds 42-44,
the seed-42 run is the primary one); lock on router_calibration 2k = cheapest policy within 1 pp of fixed ResNet101,
fixed classifiers compete, fallback is reported as fallback (the cheapest routed policy inside the budget is still
evaluated as a 'forced' arm); test 10k only after the lock file exists and its hash matches (a follow-up comparison:
the test set has been seen before). One model per image, all nine models eligible.

Router cost charged per image: 'a40' = 14% of fixed-R101 cost at B1 (the measured A40 B1 router share the project brief
quotes: 0.11-0.13 ms, about 14% of R101; the A40 summary file is not on this machine, the share is taken from the brief and
applied to both objectives), used for the LOCK; 'pc' = the PC-timed first stage of the same backbone (router_cost.json) is
reported for the locked policy. Call cost of the chosen model = routers_v2 convention (cost table 'sub' entry at 1 image);
'direct' = the same with the fixed first-stage cost of the chosen model instead (no gather/sub-batch overhead), reported only.

Experiment 1  soft-target heads: bin (control = previous B1 router), prob (true-class probability), lmargin (log p_m - log
              p_R101 of the true class, regression), knn10 / knn30 (correctness smoothed over k neighbours in the control
              head's embedding). Rule: cheapest model whose score is within margin m of R101's.
Experiment 2  conservative lock (lower image-bootstrap bound of the calibration gap >= -1 pp, one-sided 90 / 95%) and
              empirical-Bayes shrinkage of scores toward the base rate (per-model slope from 5-fold cross-fit on dev 8k).
Experiment 3  utility-trained policy: softmax policy trained on accuracy - lambda * cost, estimators ST-Gumbel, REINFORCE
              with baseline, exact expectation (reference), plain linear head or EmbedLLM-style factorised head;
              lambda grid chosen on the cross-fit fold.
Stages: fit, calibrate, test, report.
"""
from __future__ import annotations

import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy.stats import rankdata

from pc_tests import routers_v2 as R2
from pc_tests.shuffle_control import control
from hpc.a40_cascades import BUDGET_PP, lock_choice

ART = R2.ART
OUT = ART / "cluster_routers" / "b1_literature"
WORK = OUT / "work"
N, REF = R2.N, R2.REF
NAMES = R2.NAMES
OBJ = ("latency", "energy")
SEEDS = (42, 43, 44)
BBS = ("r8w2", "tiny")
A40_SHARE = 0.14
KINDS = ("bin", "prob", "lmargin", "knn10", "knn30")
GRID_P = [round(x, 4) for x in np.arange(0.0, 0.30001, 0.005)]
GRID_L = [round(x, 4) for x in np.arange(0.0, 3.0001, 0.05)]
LAMBDAS = [0.005, 0.01, 0.02, 0.03, 0.05, 0.07, 0.1, 0.15, 0.2, 0.3, 0.5]
EST = ("st", "reinforce", "exact")
HEADS3 = ("plain", "factor")
NBOOT = 1000
LOCKCFG = [("old", False), ("b90", False), ("b95", False), ("old", True), ("b90", True), ("b95", True)]


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def jdump(p, v):
    Path(p).parent.mkdir(parents=True, exist_ok=True)
    Path(p).write_text(json.dumps(v, indent=1, default=float))


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


# ------------------------------------------------------------------ data

class Data(R2.Data):
    def __init__(self):
        super().__init__()
        self.ptrue, self.lmarg = {}, {}
        for s, fn in (("dev", "cx_pc_v1/dev.npz"), ("test", "cx_pc_v1/test.npz")):
            z = np.load(ART / fn)
            assert (z["labels"] == self.labels[s]).all()
            L = np.concatenate([z["logits"].astype(np.float32),
                                np.load(ART / f"scratch32_diversity_v1/vit_{s}.npz")["logits"].astype(np.float32)], 0)
            lp = L - L.max(2, keepdims=True)
            lp = lp - np.log(np.exp(lp).sum(2, keepdims=True))
            pt = np.exp(np.take_along_axis(lp, self.labels[s][None, :, None], 2)[:, :, 0])   # 9 x n
            agree = (L.argmax(2) == self.labels[s][None]) == self.correct[s]
            assert agree.mean() > 0.995, agree.mean()
            self.ptrue[s] = pt.astype(np.float32)
            lg = np.log(np.clip(pt, 1e-4, 1.0))
            self.lmarg[s] = np.clip(lg - lg[REF][None], -6, 6).astype(np.float32)
        self.conf_ref = {s: self.confs[s][REF] for s in ("dev", "test")}

    def cost_vec(self, o, charge):
        """per-image cost of routing to model m: router charge + the call (routers_v2 'sub' convention)."""
        return charge + self.sub[o][:, 1]

    def charge(self, o, bb, mode):
        if mode == "a40":
            return A40_SHARE * self.fixed(REF, 1, o)
        return self.rcost[bb]["1"][R2.OBJ[o]]


def feats(D, bb, split):
    f, c = D.feats(bb, split)
    return np.concatenate([f, c[:, None]], 1).astype(np.float32)


# ------------------------------------------------------------------ nets and training

def torch_mod():
    import torch
    torch.set_num_threads(4)
    return torch


def make_net(dim, kind="plain", emb=32, hidden=128, rank=8):
    torch = torch_mod()
    from torch import nn

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.register_buffer("mu", torch.zeros(dim)); self.register_buffer("sd", torch.ones(dim))
            self.trunk = nn.Sequential(nn.Linear(dim, hidden), nn.ReLU(), nn.Linear(hidden, emb))
            self.kind = kind
            if kind == "plain":
                self.head = nn.Linear(emb, N)
            else:   # EmbedLLM-style: model embeddings U (N x rank) dotted with the projected router embedding
                self.proj = nn.Linear(emb, rank, bias=False)
                self.U = nn.Parameter(torch.randn(N, rank) * 0.3)
                self.b = nn.Parameter(torch.zeros(N))
                self.loga = nn.Parameter(torch.tensor(float(np.log(10.0))))

        def embed(self, x):
            return self.trunk((x - self.mu) / self.sd)

        def forward(self, x):
            z = self.embed(x)
            return self.head(z) if self.kind == "plain" else self.proj(z) @ self.U.T + self.b

    return Net()


def split_fit(n, seed):
    perm = np.random.default_rng(seed).permutation(n)
    nv = int(0.15 * n)
    return perm[nv:], perm[:nv]


def train(X, loss_fn, seed, kind="plain", epochs=200, patience=20, bs=512, lr=1e-3):
    """X: n x d float array (fit rows only). loss_fn(net, idx_tensor, train: bool) -> scalar tensor. Early stopping on the 15% holdout."""
    torch = torch_mod()
    torch.manual_seed(seed)
    tr, va = split_fit(len(X), seed)
    x = torch.as_tensor(X)
    net = make_net(X.shape[1], kind)
    net.mu.copy_(x[tr].mean(0)); net.sd.copy_(x[tr].std(0).clamp_min(1e-6))
    opt = torch.optim.Adam(net.parameters(), lr=lr, weight_decay=1e-4)
    tr_t, va_t = torch.as_tensor(tr), torch.as_tensor(va)
    best = (float("inf"), 0, None)
    for ep in range(epochs):
        net.train()
        for idx in tr_t[torch.randperm(len(tr_t))].split(bs):
            if len(idx) < 8:
                continue
            l = loss_fn(net, x, idx, True)
            opt.zero_grad(set_to_none=True); l.backward(); opt.step()
        net.eval()
        with torch.no_grad():
            v = float(loss_fn(net, x, va_t, False))
        if v < best[0]:
            best = (v, ep + 1, {k: t.detach().clone() for k, t in net.state_dict().items()})
        elif ep + 1 - best[1] >= patience:
            break
    net.load_state_dict(best[2])
    return net.eval(), dict(val_loss=best[0], best_epoch=best[1], fit_images=int(len(tr)), holdout_images=int(len(va)))


def run_net(net, X, fn):
    torch = torch_mod()
    with torch.no_grad():
        return fn(net(torch.as_tensor(X))).numpy()


# ------------------------------------------------------------------ Experiment 1: score heads

def target_matrix(D, kind, split="dev"):
    """n x 9 float targets. knn kinds are built inside fit_head from the embedding."""
    if kind == "prob":
        return D.ptrue[split].T.astype(np.float32)
    if kind == "lmargin":
        return D.lmarg[split].T.astype(np.float32)
    return D.correct[split].T.astype(np.float32)


def fit_head(D, X, kind, fit_idx, seed):
    """Train one score head on rows fit_idx of X (dev features). Returns predict(Xnew) -> n x 9 raw scores
    (probabilities for bin / prob / knn, log-margin for lmargin, with the R101 column fixed to 0)."""
    torch = torch_mod()
    import torch.nn.functional as F
    Xf = X[fit_idx]
    if kind.startswith("knn"):
        k = int(kind[3:])
        ctrl = fit_head(D, X, "bin", fit_idx, seed)
        Z = ctrl.embed(Xf)
        zt = torch.as_tensor((Z - Z.mean(0)) / (Z.std(0) + 1e-6))
        dm = torch.cdist(zt, zt)
        dm.fill_diagonal_(float("inf"))
        nn_idx = dm.topk(k, largest=False).indices.numpy()
        Cf = D.correct["dev"].T[fit_idx].astype(np.float32)
        T = Cf[nn_idx].mean(1)                                   # n_fit x 9 smoothed correctness
    else:
        T = target_matrix(D, kind)[fit_idx]
    Tt = torch.as_tensor(T)
    w = torch.ones(N); w[REF] = 0.0 if kind == "lmargin" else 1.0

    def loss_fn(net, x, idx, tr):
        o = net(x[idx])
        if kind == "lmargin":
            return (F.smooth_l1_loss(o, Tt[idx], reduction="none") * w).mean()
        return F.binary_cross_entropy_with_logits(o, Tt[idx])

    net, info = train(Xf, loss_fn, seed)

    class P:
        def __call__(self, Xn):
            if kind == "lmargin":
                s = run_net(net, Xn, lambda o: o)
                s[:, REF] = 0.0
                return s
            return run_net(net, Xn, lambda o: o.sigmoid())

        def embed(self, Xn):
            with torch.no_grad():
                return net.embed(torch.as_tensor(Xn)).numpy()
    p = P()
    p.info = info
    return p


def eval_target(D, kind, split):
    """raw per-image quantity the head's score is compared with in shrinkage / diagnostics."""
    if kind == "prob":
        return D.ptrue[split].T
    if kind == "lmargin":
        return D.lmarg[split].T
    return D.correct[split].T.astype(np.float32)


def crossfit(D, X, kind, seed, folds=5):
    """OOF scores on dev 8k (rows of X indexed by D.dev)."""
    dev = D.dev
    rng = np.random.default_rng(1000 + seed)
    fid = rng.permutation(len(dev)) % folds
    oof = np.zeros((len(dev), N), np.float32)
    for f in range(folds):
        fit = dev[fid != f]
        oof[fid == f] = fit_head(D, X, kind, fit, seed)(X[dev[fid == f]])
    return oof


def shrink_params(oof, tgt):
    """per-model (base rate b_m, slope lam_m in [0,1]) from cross-fit pairs (score, target)."""
    b = tgt.mean(0)
    lam = np.ones(N)
    for m in range(N):
        s = oof[:, m]
        v = s.var()
        if v > 1e-12:
            lam[m] = float(np.clip(np.cov(s, tgt[:, m])[0, 1] / v, 0.0, 1.0))
    return b, lam


def apply_shrink(S, b, lam, kind):
    out = b[None] + lam[None] * (S - b[None])
    if kind == "lmargin":
        out[:, REF] = 0.0
    return out


# ------------------------------------------------------------------ Experiment 3: utility policy

def fit_policy(D, X, o, lam, est, head, seed, fit_idx):
    """returns act(Xnew) -> chosen model per image. Utility = correct - lam * cost/cost_R101 (router charge included)."""
    torch = torch_mod()
    import torch.nn.functional as F
    cost = D.cost_vec(o, D.charge(o, None, "a40"))
    cn = torch.as_tensor((cost / D.fixed(REF, 1, o)).astype(np.float32))
    Cf = torch.as_tensor(D.correct["dev"].T[fit_idx].astype(np.float32))
    U = Cf - lam * cn[None]
    gen = torch.Generator(); gen.manual_seed(seed)

    def logits_of(net, xb):
        o_ = net(xb)
        if head == "plain":
            return o_
        return net.loga.exp() * (o_.sigmoid() - lam * cn[None])

    def loss_fn(net, x, idx, tr):
        lg = logits_of(net, x[idx])
        u = U[idx]
        pi = lg.softmax(1)
        if not tr or est == "exact":
            return -(pi * u).sum(1).mean() + (0.0 if not tr else 0.0)
        if est == "st":
            y = F.gumbel_softmax(lg, tau=1.0, hard=True)
            return -(y * u).sum(1).mean()
        a = torch.multinomial(pi.detach(), 1, generator=gen)[:, 0]
        r = u.gather(1, a[:, None])[:, 0]
        base = (r.sum() - r) / max(len(r) - 1, 1)                       # leave-one-out baseline
        return -((r - base) * F.log_softmax(lg, 1).gather(1, a[:, None])[:, 0]).mean()

    net, info = train(X[fit_idx], loss_fn, seed, kind=head, epochs=200 if est != "reinforce" else 300,
                      patience=20 if est != "reinforce" else 40)

    def act(Xn):
        with torch.no_grad():
            lg = logits_of(net, torch.as_tensor(Xn))
        return lg.argmax(1).numpy()
    act.info = info
    return act


def oof_policy_gap(D, X, o, lam, head, seed, folds=5):
    """cross-fit OOF operating point of the exact-expectation policy: (gap pp vs R101, share leaving R101)."""
    dev = D.dev
    fid = np.random.default_rng(2000 + seed).permutation(len(dev)) % folds
    lab = np.zeros(len(dev), int)
    for f in range(folds):
        act = fit_policy(D, X, o, lam, "exact", head, seed, dev[fid != f])
        lab[fid == f] = act(X[dev[fid == f]])
    C = D.correct["dev"][:, dev]
    gap = 100 * (C[lab, np.arange(len(dev))].mean() - C[REF].mean())
    return float(gap), float((lab != REF).mean())


# ------------------------------------------------------------------ fit stage

def auroc(y, s):
    y = np.asarray(y).astype(bool)
    if y.all() or (~y).all():
        return float("nan")
    r = rankdata(s)
    n1, n0 = y.sum(), (~y).sum()
    return float((r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def st_fit(D, seed, bb):
    path = WORK / f"fit_{seed}_{bb}.npz"
    if path.exists():
        return
    X = {s: feats(D, bb, s) for s in ("dev", "test")}
    dev = D.dev
    res, meta = {}, {}
    for kind in KINDS:
        t0 = time.time()
        head = fit_head(D, X["dev"], kind, dev, seed)
        S = {"cal": head(X["dev"][D.cal]), "test": head(X["test"]), "dev": head(X["dev"][dev])}
        oof = crossfit(D, X["dev"], kind, seed)
        tgt_dev = eval_target(D, kind, "dev")[dev]
        b, lam = shrink_params(oof, tgt_dev)
        res.update({f"{kind}/S_cal": S["cal"], f"{kind}/S_test": S["test"], f"{kind}/oof": oof,
                    f"{kind}/b": b, f"{kind}/lam": lam})
        # calibration diagnostics: AUROC of score vs correctness (non-reference models), Brier / MSE
        Cc = D.correct["dev"][:, D.cal]
        nr = [m for m in range(N) if m != REF]
        au = [auroc(Cc[m], S["cal"][:, m]) for m in nr]
        tg = eval_target(D, kind, "dev")[D.cal]
        meta[kind] = dict(info=head.info, auroc_cal_mean=float(np.nanmean(au)), auroc_cal=dict(zip([NAMES[m] for m in nr], au)),
                          brier_vs_correct=(float(((S["cal"][:, nr] - Cc[nr].T) ** 2).mean()) if kind in ("bin", "knn10", "knn30", "prob") else None),
                          mse_vs_own_target=float(((S["cal"][:, nr] - tg[:, nr]) ** 2).mean()),
                          shrink_lam={NAMES[m]: float(lam[m]) for m in range(N)}, base={NAMES[m]: float(b[m]) for m in range(N)})
        log("fit", seed, bb, kind, f"{time.time() - t0:.0f}s", "auroc", round(meta[kind]["auroc_cal_mean"], 3))
    # ---- experiment 3
    for o in OBJ:
        for head in HEADS3:
            ok = {}
            for lam in LAMBDAS:
                ok[lam] = oof_policy_gap(D, X["dev"], o, lam, head, seed)
            near = [l for l in LAMBDAS if -1.75 <= ok[l][0] <= 0.25 and ok[l][1] > 0.005]
            if len(near) < 3:
                near = sorted(LAMBDAS, key=lambda l: abs(ok[l][0] + 0.9))[:3]
            near = sorted(near)
            meta[f"policy/{o}/{head}/oof"] = {str(l): ok[l] for l in LAMBDAS}
            meta[f"policy/{o}/{head}/grid"] = near
            for est in EST:
                for lam in near:
                    act = fit_policy(D, X["dev"], o, lam, est, head, seed, dev)
                    res[f"pol/{o}/{head}/{est}/{lam}/cal"] = act(X["dev"][D.cal])
                    res[f"pol/{o}/{head}/{est}/{lam}/test"] = act(X["test"])
            log("fit policy", seed, bb, o, head, "grid", near)
    WORK.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **res)
    jdump(WORK / f"fit_{seed}_{bb}.json", meta)


# ------------------------------------------------------------------ evaluation helpers

class Boot:
    def __init__(self, n, seed=0):
        rng = np.random.default_rng(seed)
        self.W = rng.multinomial(n, np.full(n, 1.0 / n), NBOOT).astype(np.float32) / n     # image bootstrap weights

    def ci(self, d, level=95):
        v = self.W @ np.asarray(d, np.float32)
        a = (100 - level) / 2
        return [float(np.percentile(v, a)), float(np.percentile(v, 100 - a))]

    def lower(self, d, level):          # one-sided lower bound
        return float(np.percentile(self.W @ np.asarray(d, np.float32), 100 - level))


def assign(S, order, m):
    ok = (S - S[:, [REF]]) >= -m - 1e-9
    return np.asarray(order)[ok[:, order].argmax(1)]


def costs(D, lab, o, charge):
    return float((charge + D.sub[o][lab, 1]).mean())


def candidate_stats(D, split, idx, lab, o, bb, bt=None):
    """accuracy, share, cost under the lock charge ('a40'), reporting savings."""
    C = D.correct[split]
    ref = D.fixed(REF, 1, o)
    got = C[lab, idx]
    ch_a = D.charge(o, bb, "a40")
    cost_a = costs(D, lab, o, ch_a)
    return dict(acc=100 * float(got.mean()), cost={o: cost_a}, saving_pct=100 * (1 - cost_a / ref),
                leave_share=100 * float((lab != REF).mean()))


def run_lock(D, kind, S, grid, o, bb, rule, boot, order):
    """Candidates over the margin grid for scores S (cal), then the lock under `rule` in old / b90 / b95."""
    Cc = D.correct["dev"]
    idx = D.cal
    ref_c = Cc[REF, idx].astype(float)
    ref_acc = 100 * ref_c.mean()
    cands = []
    for m in grid:
        lab = assign(S, order, m)
        st = candidate_stats(D, "dev", idx, lab, o, bb)
        d = 100 * (Cc[lab, idx].astype(float) - ref_c)
        st.update(policy=dict(family="margin", m=m, order=order, name=f"m={m}"), lab=lab,
                  lo90=boot.lower(d, 90), lo95=boot.lower(d, 95))
        cands.append(st)
    cands = [c for c in cands if c["leave_share"] > 0]
    fixed_c = []
    for j in range(N):
        d = 100 * (Cc[j, idx].astype(float) - ref_c)
        fixed_c.append(dict(policy=dict(family="fixed", model=j, name=f"fixed {NAMES[j]}"), acc=100 * float(Cc[j, idx].mean()),
                            cost={o: D.fixed(j, 1, o)}, lo90=boot.lower(d, 90), lo95=boot.lower(d, 95), saving_pct=100 * (1 - D.fixed(j, 1, o) / D.fixed(REF, 1, o)),
                            leave_share=100.0 * float(j != REF)))

    def pick(pool):
        if rule == "old":
            ok = [c for c in pool if c["acc"] >= ref_acc - BUDGET_PP - 1e-9]
        else:
            key = "lo90" if rule == "b90" else "lo95"
            ok = [c for c in pool if c[key] >= -BUDGET_PP - 1e-9]
        return min(ok, key=lambda c: (c["cost"][o], -c["acc"])) if ok else None

    ch = pick(cands + fixed_c)
    forced = pick(cands)
    return ch, forced, ref_acc


def stats_on(D, split, idx, lab, o, bb, boot, conf_ref):
    """gap / random-mix lift / shuffle / savings for a label vector over images idx of `split`."""
    C = D.correct[split]
    ref = C[REF, idx].astype(float)
    got = C[lab, idx].astype(float)
    n = len(idx)
    share = np.bincount(lab, minlength=N) / n
    rnd = share @ C[:, idx].astype(float)
    r = dict(acc=100 * got.mean(), gap_pp=100 * (got - ref).mean(), gap_ci=boot.ci(100 * (got - ref)),
             random_mix_gap_pp=100 * (rnd - ref).mean(), lift_pp=100 * (got - rnd).mean(), lift_ci=boot.ci(100 * (got - rnd)),
             leave_share=100 * float((lab != REF).mean()),
             model_share={NAMES[j]: round(100 * float(share[j]), 2) for j in range(N) if share[j] > 0})
    g2, e2 = control(lab[:, None], idx[:, None], C, conf_ref)
    r["shuffle_added_pp"] = 100 * float((g2 - e2).mean())
    r["shuffle_added_ci"] = boot.ci(100 * (g2[:, 0] - e2[:, 0]))
    fix = D.fixed(REF, 1, o)
    for k, mode in (("a40", "a40"), ("pc", "pc")):
        c = costs(D, lab, o, D.charge(o, bb, mode))
        r[f"saving_{k}_pct"] = 100 * (1 - c / fix)
    # reporting only: other objective, direct-call cost basis, no router (random mix has none)
    r["saving_nocharge_pct"] = 100 * (1 - float(D.sub[o][lab, 1].mean()) / fix)
    r["saving_direct_a40_pct"] = 100 * (1 - float((D.charge(o, bb, "a40") + np.array([D.fixed(j, 1, o) for j in range(N)])[lab]).mean()) / fix)
    for o2 in OBJ:
        r[f"saving_{o2}_a40_pct"] = 100 * (1 - costs(D, lab, o2, D.charge(o2, bb, "a40")) / D.fixed(REF, 1, o2))
        r[f"saving_{o2}_pc_pct"] = 100 * (1 - costs(D, lab, o2, D.charge(o2, bb, "pc")) / D.fixed(REF, 1, o2))
    return r


# ------------------------------------------------------------------ calibrate / test

def scores_for(Z, kind, shrink, split):
    S = Z[f"{kind}/S_{split}"].astype(np.float64)
    if shrink:
        S = apply_shrink(S, Z[f"{kind}/b"], Z[f"{kind}/lam"], kind)
    return S


def st_calibrate(D):
    boot = Boot(len(D.cal), 3)
    lock, files = {}, {}
    for seed in SEEDS:
        for bb in BBS:
            p = WORK / f"fit_{seed}_{bb}.npz"
            files[str(p)] = sha(p)
            Z = np.load(p)
            for o in OBJ:
                order = D.order(1, o)
                for kind in KINDS:
                    grid = GRID_L if kind == "lmargin" else GRID_P
                    for rule, shrink in LOCKCFG:
                        S = scores_for(Z, kind, shrink, "cal")
                        ch, fo, ref_acc = run_lock(D, kind, S, grid, o, bb, rule, boot, order)
                        key = f"{seed}|{bb}|{kind}|{rule}{'+shrink' if shrink else ''}|{o}"
                        lock[key] = pack_lock(D, ch, fo, ref_acc, o, bb, boot, seed, bb, kind, rule, shrink)
                for head in HEADS3:
                    for est in EST:
                        Cc = D.correct["dev"]
                        idx = D.cal
                        ref_c = Cc[REF, idx].astype(float)
                        ref_acc = 100 * ref_c.mean()
                        cands = []
                        meta = json.loads((WORK / f"fit_{seed}_{bb}.json").read_text())
                        for lam in meta[f"policy/{o}/{head}/grid"]:
                            lab = Z[f"pol/{o}/{head}/{est}/{lam}/cal"].astype(int)
                            st = candidate_stats(D, "dev", idx, lab, o, bb)
                            st.update(policy=dict(family="policy", lam=lam, name=f"lambda={lam}"), lab=lab)
                            cands.append(st)
                        cands = [c for c in cands if c["leave_share"] > 0]
                        fixed_c = [dict(policy=dict(family="fixed", model=j, name=f"fixed {NAMES[j]}"), acc=100 * float(Cc[j, idx].mean()),
                                        cost={o: D.fixed(j, 1, o)}) for j in range(N)]
                        ch = lock_choice(cands + fixed_c, ref_acc, o, BUDGET_PP)
                        fo = lock_choice(cands, ref_acc, o, BUDGET_PP)
                        key = f"{seed}|{bb}|pol-{head}-{est}|old|{o}"
                        lock[key] = pack_lock(D, ch, fo, ref_acc, o, bb, boot, seed, bb, f"pol-{head}-{est}", "old", False)
            log("calibrated", seed, bb)
    jdump(OUT / "lock.json", dict(phase="calibration", test_evaluated=False, files=files, budget_pp=BUDGET_PP,
                                  router_share_a40=A40_SHARE, locked=lock))


def pack_lock(D, ch, fo, ref_acc, o, bb, boot, seed, bbname, kind, rule, shrink):
    def one(c):
        if c is None:
            return None
        lab = c.get("lab")
        d = dict(policy=c["policy"], cal_acc=c["acc"], cal_gap_pp=c["acc"] - ref_acc)
        if lab is not None:
            d["cal"] = stats_on(D, "dev", D.cal, lab, o, bb, boot, D.conf_ref["dev"])
        return d
    return dict(seed=seed, backbone=bbname, kind=kind, rule=rule, shrink=shrink, objective=o, ref_acc=ref_acc,
                chosen=one(ch), fallback=ch is None or ch["policy"]["family"] == "fixed", forced=one(fo))


def st_test(D):
    lock = json.loads((OUT / "lock.json").read_text())
    for p, h in lock["files"].items():
        if sha(p) != h:
            sys.exit(f"locked file changed: {p}")
    boot = Boot(len(D.labels["test"]), 4)
    idx = np.arange(len(D.labels["test"]))
    Zc = {}
    rows = []
    C = D.correct["test"]
    for key, L in lock["locked"].items():
        seed, bb, o = L["seed"], L["backbone"], L["objective"]
        Z = Zc.setdefault((seed, bb), np.load(WORK / f"fit_{seed}_{bb}.npz"))
        order = D.order(1, o)
        arms = [("locked", L["chosen"])]
        if L["fallback"] and L["forced"]:
            arms.append(("forced", L["forced"]))
        for tag, c in arms:
            if c is None:
                continue
            pol = c["policy"]
            if pol["family"] == "fixed":
                lab = np.full(len(idx), pol["model"])
            elif pol["family"] == "margin":
                lab = assign(scores_for(Z, L["kind"], L["shrink"], "test"), order, pol["m"])
            else:
                _, head, est = L["kind"].split("-")
                lab = Z[f"pol/{o}/{head}/{est}/{pol['lam']}/test"].astype(int)
            r = stats_on(D, "test", idx, lab, o, bb, boot, D.conf_ref["test"])
            r.update(key=key, arm=tag, seed=seed, backbone=bb, kind=L["kind"], rule=L["rule"], shrink=L["shrink"], objective=o,
                     policy=pol["name"], policy_family=pol["family"], fallback=L["fallback"], cal_gap_pp=c["cal_gap_pp"],
                     cal=c.get("cal"))
            rows.append(r)
    jdump(OUT / "test_rows.json", rows)
    log("test rows", len(rows))


def main():
    sts = sys.argv[1:] or ["fit", "calibrate", "test", "report"]
    D = Data()
    for st in sts:
        if st == "fit":
            WORK.mkdir(parents=True, exist_ok=True)
            import os
            for seed in [int(v) for v in os.environ.get('B1_SEEDS', '42,43,44').split(',')]:
                for bb in BBS:
                    st_fit(D, seed, bb)
        elif st == "calibrate":
            st_calibrate(D)
        elif st == "test":
            if not (OUT / "lock.json").exists():
                sys.exit("no calibration lock")
            st_test(D)
        elif st == "report":
            from pc_tests import b1_literature_report as BR
            BR.report(D)
        log("done", st)


if __name__ == "__main__":
    main()
