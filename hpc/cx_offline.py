"""Offline fitting, calibration lock and held-out evaluation for the complementary-experts study (CPU is enough).

Phases
  groups     class groups for design (2) from the soft confusion of R101 and MNv3-L on development data only
             (classifier_validation + router_train): spectral embedding + balanced assignment -> groups.json
  calibrate  fits on development 8k, evaluates every arm on router_calibration 2k, locks per batch size and objective:
               budget  cheapest arm within 1 pp of ResNet101 (fixed classifiers compete)
               gain    most accurate arm that beats ResNet101 on calibration AND is cheaper than it; else fallback
             Writes calibration/{arms_cal.json, lock.json, params.pt, calibration.md}. Never opens a test file.
  heldout    checks the lock (input hashes, code hash), opens the test dumps once, evaluates the locked arms and the
             strengths-vs-difficulty controls on the official test 10k (a follow-up comparison: seen before).

Arms
  fixed-<m>                 one bank model
  fusion-<type>-<set>       designs (4): log-linear fusion of 2-3 non-R101 bank models, per-model temperature;
                            type static (one weight vector) | adapt (per-image weights from an MLP on the members'
                            confidence/agreement statistics) | adaptfeat (adapt + MNv3-L features; sets with MNv3-L)
  featroute-{batch,image}-l design (3): MNv3-L runs anyway; an MLP on its block-2/4 pooled features and pre-logits
                            predicts, per image, whether MNv3-L alone or MNv3-L fused with each other model is right;
                            per request (batch) or per image (sub-batches): argmax of predicted accuracy - l * cost
  sys-<name>-{image,batch}  designs (1)/(2): trained shared-trunk systems (hpc/cx_train.py dumps); one branch per
                            image (gather/scatter) or one branch per request (mean gate probabilities)
Costs: stage A A40 TensorRT FP16 pipeline costs per model and batch size (a40_engines_v1/costs_pipeline.json); a
fusion costs the sum of its members (an upper bound: preprocessing is counted once per member); sub-batches are padded
to the next static profile. The trained systems have no A40 cost yet: they use MNv3-L's cost as a PROXY and are marked
so; hpc/cx_path.py measures the real trunk/branch path.
Strengths controls (all with the prespecified difficulty score = MNv3-L max softmax probability, from the bank dump):
  swap       difficulty-stratified swap of decisions (weights / branch assignments / per-image scores) within requests
             and difficulty bins (B1: across requests), with the fraction of decisions it actually changed
  diffgate   (systems) a gate that sees only the difficulty score, at the system's development branch shares
  static     (fusion) the same members with one fixed weight vector; (featroute) the best fixed partner
  dense      (systems) the trunk with one branch trained the same way (pass it as a system named dense...)
Only accuracy, latency and energy are reported.
"""
from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path
import sys

import numpy as np

from hpc import cx_common as C
from hpc.a40_serving import make_stream

PROBES = (1, 8, 16, 32, 64, 128)
POOL = [j for j in range(8) if j != C.REF]                       # fusion members: every non-R101 model
PARTNERS = [j for j in range(8) if j not in (C.REF, C.ANCHOR)]   # featroute options besides "MNv3-L alone"
LAMBDAS = (0.0, 0.01, 0.02, 0.03, 0.05, 0.075, 0.1, 0.15, 0.2, 0.3, 0.5, 1.0)
SEEDS = (42, 45, 48)
DRAWS = 5           # stream draws per batch size (paired across arms)
SWAP_REPS = 20
BINS = 10


# ------------------------------------------------------------------ small numerics

def softmax(z, T=1.0):
    z = z / T
    z = z - z.max(-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(-1, keepdims=True)


def log_softmax(z, T=1.0):
    z = z / T
    z = z - z.max(-1, keepdims=True)
    return z - np.log(np.exp(z).sum(-1, keepdims=True))


def fit_temperature(logits, y):
    grid = np.exp(np.linspace(np.log(0.5), np.log(4.0), 41))
    nll = [-log_softmax(logits, T)[np.arange(len(y)), y].mean() for T in grid]
    return float(grid[int(np.argmin(nll))])


def conf_stats(p):
    s = np.sort(p, -1)
    ent = -(p * np.log(np.clip(p, 1e-12, 1))).sum(-1)
    return np.stack([s[:, -1], s[:, -1] - s[:, -2], ent], 1)


def member_features(probs):
    """probs: list of (n,100) calibrated probabilities -> (n, d) gate inputs."""
    m = len(probs)
    am = [p.argmax(1) for p in probs]
    cols = [conf_stats(p) for p in probs]
    for a, b in itertools.combinations(range(m), 2):
        cols.append((am[a] == am[b]).astype(float)[:, None])
    for a, b in itertools.permutations(range(m), 2):
        cols.append(probs[a][np.arange(len(am[b])), am[b]][:, None])
    return np.concatenate(cols, 1)


def quantile_bins(score, edges):
    return np.clip(np.searchsorted(edges, score, side="right") - 1, 0, len(edges) - 2)


def stratified_shuffle(n, key_bins, bt, rng):
    """Permutation src (n,) such that image i takes the decision of image src[i], with i and src[i] in the same
    difficulty bin and, when bt is given, the same request (images outside bt keep their own)."""
    src = np.arange(n)
    if bt is None:
        groups = key_bins.astype(np.int64)
        members = np.arange(n)
    else:
        members = bt.ravel()
        groups = np.repeat(np.arange(len(bt)), bt.shape[1]) * (int(key_bins.max()) + 1) + key_bins[members]
    pos = members[np.argsort(groups, kind="stable")]
    shuf = members[np.lexsort((rng.random(len(members)), groups))]
    src[pos] = shuf
    return src


# ------------------------------------------------------------------ torch heads (CPU)

def _torch():
    import torch
    torch.set_num_threads(max(1, int(__import__("os").environ.get("SLURM_CPUS_PER_TASK", "8"))))
    return torch


def fit_fusion(lps, feats, y, kind, seed, holdout=0.15, steps=600):
    """lps: (m,n,100) member log-probs; feats: (n,d) or None. Returns (params dict, weight fn)."""
    torch = _torch()
    from torch import nn
    torch.manual_seed(seed)
    m, n = lps.shape[:2]
    L = torch.as_tensor(lps, dtype=torch.float32)
    Y = torch.as_tensor(y)
    perm = np.random.default_rng(seed).permutation(n)
    va, tr = perm[:int(holdout * n)], perm[int(holdout * n):]
    if kind == "static":
        net = nn.ParameterDict(dict(theta=nn.Parameter(torch.zeros(m))))
        weights = lambda ix: (m * net["theta"].softmax(0))[None].expand(len(ix), m)
        lr = 0.05
    else:
        Fz = torch.as_tensor(feats, dtype=torch.float32)
        mu, sd = Fz[tr].mean(0), Fz[tr].std(0).clamp_min(1e-6)
        net = nn.Sequential(nn.Linear(Fz.shape[1], 32), nn.ReLU(), nn.Dropout(0.1), nn.Linear(32, m))
        nn.init.zeros_(net[-1].weight); nn.init.zeros_(net[-1].bias)
        net.register_buffer("mu", mu); net.register_buffer("sd", sd)
        weights = lambda ix: m * net(((Fz[ix] - net.mu) / net.sd)).softmax(1)
        lr = 0.01
    opt = torch.optim.Adam(net.parameters(), lr=lr, weight_decay=1e-3 if kind != "static" else 0.0)
    tr_t, va_t = torch.as_tensor(tr), torch.as_tensor(va)

    def loss(ix):
        w = weights(ix)
        z = (w.T[:, :, None] * L[:, ix]).sum(0)
        return torch.nn.functional.cross_entropy(z, Y[ix])

    best = (float("inf"), None, 0)
    for step in range(steps):
        net.train()
        l = loss(tr_t)
        opt.zero_grad(); l.backward(); opt.step()
        if step % 5 == 4:
            net.eval()
            with torch.no_grad():
                v = float(loss(va_t))
            if v < best[0] - 1e-5:
                best = (v, {k: t.detach().clone() for k, t in net.state_dict().items()}, step)
            elif step - best[2] > 100:
                break
    net.load_state_dict(best[1]); net.eval()
    return net, dict(val_nll=best[0], steps=best[2] + 1)


def fusion_weights(net, kind, m, feats):
    torch = _torch()
    with torch.no_grad():
        if kind == "static":
            w = (m * net["theta"].softmax(0)).numpy()
            return np.broadcast_to(w, (len(feats) if feats is not None else 1, m)).copy()
        Fz = torch.as_tensor(feats, dtype=torch.float32)
        return (m * net((Fz - net.mu) / net.sd).softmax(1)).numpy()


def fit_featroute(X, Q, seed, holdout=0.15, epochs=300):
    """X: (n,d) anchor features, Q: (n,o) 0/1 correctness of each option. Multi-label BCE MLP."""
    torch = _torch()
    from torch import nn
    torch.manual_seed(seed)
    n = len(X)
    perm = np.random.default_rng(seed).permutation(n)
    va, tr = perm[:int(holdout * n)], perm[int(holdout * n):]
    Xt, Qt = torch.as_tensor(X, dtype=torch.float32), torch.as_tensor(Q, dtype=torch.float32)
    net = nn.Sequential(nn.Linear(X.shape[1], 64), nn.ReLU(), nn.Dropout(0.2), nn.Linear(64, Q.shape[1]))
    net.register_buffer("mu", Xt[tr].mean(0)); net.register_buffer("sd", Xt[tr].std(0).clamp_min(1e-6))
    f = lambda ix: net((Xt[ix] - net.mu) / net.sd)
    opt = torch.optim.Adam(net.parameters(), lr=1e-3, weight_decay=1e-3)
    bce = torch.nn.functional.binary_cross_entropy_with_logits
    best = (float("inf"), None, 0)
    tr_t, va_t = torch.as_tensor(tr), torch.as_tensor(va)
    for ep in range(epochs):
        net.train()
        for ix in tr_t[torch.randperm(len(tr_t))].split(256):
            l = bce(f(ix), Qt[ix]); opt.zero_grad(); l.backward(); opt.step()
        net.eval()
        with torch.no_grad():
            v = float(bce(f(va_t), Qt[va_t]))
        if v < best[0] - 1e-5:
            best = (v, {k: t.detach().clone() for k, t in net.state_dict().items()}, ep)
        elif ep - best[2] > 25:
            break
    net.load_state_dict(best[1]); net.eval()
    return net, dict(val_bce=best[0], epochs=best[2] + 1)


def featroute_prob(net, X):
    torch = _torch()
    with torch.no_grad():
        return torch.sigmoid(net((torch.as_tensor(X, dtype=torch.float32) - net.mu) / net.sd)).numpy()


# ------------------------------------------------------------------ data

class Bank:
    def __init__(self, path):
        z = np.load(path)
        self.logits = z["logits"].astype(np.float32)
        self.y, self.role = z["labels"].astype(np.int64), z["role"]
        self.X = np.concatenate([z["anchor_f2"], z["anchor_f4"], z["anchor_pre"]], 1).astype(np.float32)
        self.n = len(self.y)

    def take(self, mask):
        b = Bank.__new__(Bank)
        b.logits, b.y, b.role, b.X = self.logits[:, mask], self.y[mask], self.role[mask], self.X[mask]
        b.n = int(mask.sum())
        return b


def anchor_features(bank, T):
    p = softmax(bank.logits[C.ANCHOR], T[C.ANCHOR])
    return np.concatenate([bank.X, conf_stats(p)], 1)


def load_costs(stage_a):
    return C.stage_a_costs(stage_a, PROBES)


def pad_cost(costs, o, j, k):
    """Whole-request cost of a k-image sub-batch of model j, padded to the next static profile."""
    if k == 0:
        return 0.0
    up = next(p for p in PROBES if p >= k)
    return float(costs[o][up][j])


# ------------------------------------------------------------------ arms -> per-request outcomes on a stream

def streams(n, b, draws=DRAWS, base_seed=7000):
    return [make_stream(n, b, np.random.default_rng(base_seed + 97 * b + d))[0] for d in range(draws)]


def eval_image_arm(correct, members, costs, bts):
    """Per-image arm with a fixed set of models run on every request (fixed / fusion)."""
    out = {}
    for b, sts in bts.items():
        acc = float(np.mean([correct[bt].mean() for bt in sts])) * 100
        out[b] = dict(acc=acc, cost={o: float(sum(costs[o][b][j] for j in members)) / b for o in C.OBJECTIVES})
    return out


def eval_dispatch_arm(correct_by_choice, choice, base_members, costs, bts, proxy_cost=None):
    """Per-image choice among options (sub-batches). correct_by_choice: (o,n) bool; choice: (n,) option index;
    base_members: models every request runs; option models: list per option (or None for none)."""
    out = {}
    for b, sts in bts.items():
        accs, cs = [], {o: [] for o in C.OBJECTIVES}
        for bt in sts:
            ch = choice[bt]
            accs.append(correct_by_choice[ch, bt].mean())
            for o in C.OBJECTIVES:
                c = sum(costs[o][b][j] for j in base_members)
                for opt, models in enumerate(proxy_cost["options"]):
                    k = (ch == opt).sum(1)
                    for j in models:
                        c = c + np.array([pad_cost(costs, o, j, int(kk)) for kk in k])
                cs[o].append(np.mean(c) / b)
        out[b] = dict(acc=100 * float(np.mean(accs)), cost={o: float(np.mean(v)) for o, v in cs.items()})
    return out


def eval_batch_arm(correct_by_choice, score, option_models, base_members, costs, bts, lam=0.0, cost_rel=True):
    """One option per request: argmax_o mean_i score[o,i] - lam * extra_cost_o(b)/cost_R101(b)."""
    out = {}
    for b, sts in bts.items():
        accs, cs = [], {o: [] for o in C.OBJECTIVES}
        rel = np.array([sum(costs["latency"][b][j] for j in ms) for ms in option_models]) / costs["latency"][b][C.REF]
        for bt in sts:
            s = score[:, bt].mean(2) - lam * rel[:, None]           # o x nb
            ch = s.argmax(0)
            accs.append(correct_by_choice[ch[:, None], bt].mean())
            for o in C.OBJECTIVES:
                base = sum(costs[o][b][j] for j in base_members)
                extra = np.array([sum(costs[o][b][j] for j in option_models[c]) for c in ch])
                cs[o].append(float(np.mean(base + extra)) / b)
        out[b] = dict(acc=100 * float(np.mean(accs)), cost={o: float(np.mean(v)) for o, v in cs.items()})
    return out


# ------------------------------------------------------------------ fitting (development) and arm predictions

def fit_all(dev, systems_dev):
    """Everything fitted on development data. Returns params (torch-saveable) and a predict(bank, systems) fn."""
    torch = _torch()
    T = [fit_temperature(dev.logits[j], dev.y) for j in range(8)]
    params = dict(T=T, fusion={}, featroute={}, systems={})
    lp_dev = np.stack([log_softmax(dev.logits[j], T[j]) for j in range(8)])
    pr_dev = np.exp(lp_dev)
    afe_dev = anchor_features(dev, T)
    for size in (2, 3):
        for S in itertools.combinations(POOL, size):
            feats = member_features([pr_dev[j] for j in S])
            for kind in ("static", "adapt", "adaptfeat"):
                if kind == "adaptfeat" and C.ANCHOR not in S:
                    continue
                F = None if kind == "static" else (feats if kind == "adapt" else np.concatenate([feats, afe_dev], 1))
                nets = [fit_fusion(lp_dev[list(S)], F, dev.y, kind, s) for s in SEEDS]
                params["fusion"][(kind, S)] = [(n_.state_dict(), meta) for n_, meta in nets]
                C.log(event="fusion_fit", kind=kind, set=[C.SHORT[j] for j in S],
                      val_nll=[round(m_["val_nll"], 4) for _, m_ in nets])
    # featroute options: MNv3-L alone, or MNv3-L + partner (static pair fusion)
    Q = [lp_dev[C.ANCHOR].argmax(1) == dev.y]
    for j in PARTNERS:
        Q.append(fused_pred(params, "static", tuple(sorted((C.ANCHOR, j))), lp_dev, None) == dev.y)
    Q = np.stack(Q, 1).astype(np.float32)
    nets = [fit_featroute(afe_dev, Q, s) for s in SEEDS]
    params["featroute"] = [(n_.state_dict(), meta) for n_, meta in nets]
    C.log(event="featroute_fit", val_bce=[round(m_["val_bce"], 4) for _, m_ in nets])
    for name, sd in systems_dev.items():
        params["systems"][name] = system_params(sd, dev)
    return params


def _rebuild_fusion(state, kind, m, d):
    torch = _torch()
    from torch import nn
    if kind == "static":
        net = nn.ParameterDict(dict(theta=nn.Parameter(torch.zeros(m))))
    else:
        net = nn.Sequential(nn.Linear(d, 32), nn.ReLU(), nn.Dropout(0.1), nn.Linear(32, m))
        net.register_buffer("mu", torch.zeros(d)); net.register_buffer("sd", torch.ones(d))
    net.load_state_dict(state); net.eval()
    return net


def fusion_bag_weights(params, kind, S, feats):
    m = len(S)
    ws = []
    for state, _ in params["fusion"][(kind, S)]:
        d = 0 if feats is None else feats.shape[1]
        ws.append(fusion_weights(_rebuild_fusion(state, kind, m, d), kind, m, feats))
    return np.mean(ws, 0)


def fusion_inputs(params, kind, S, lp, afe):
    if kind == "static":
        return None
    f = member_features([np.exp(lp[j]) for j in S])
    return f if kind == "adapt" else np.concatenate([f, afe], 1)


def fused_pred(params, kind, S, lp, afe, weights=None):
    if weights is None:
        F = fusion_inputs(params, kind, S, lp, afe)
        weights = fusion_bag_weights(params, kind, S, F)
        if kind == "static":
            weights = np.broadcast_to(weights[:1], (lp.shape[1], len(S)))
    z = (weights.T[:, :, None] * lp[list(S)]).sum(0)
    return z.argmax(1)


def featroute_scores(params, afe):
    torch = _torch()
    from torch import nn
    outs = []
    for state, _ in params["featroute"]:
        net = nn.Sequential(nn.Linear(afe.shape[1], 64), nn.ReLU(), nn.Dropout(0.2), nn.Linear(64, len(PARTNERS) + 1))
        net.register_buffer("mu", torch.zeros(afe.shape[1])); net.register_buffer("sd", torch.ones(afe.shape[1]))
        net.load_state_dict(state); net.eval()
        outs.append(featroute_prob(net, afe))
    return np.mean(outs, 0).T                                     # options x n


def system_params(sd, dev):
    """Development statistics of a trained system: branch shares and the difficulty-only gate mapping."""
    route = sd["gate"].argmax(1)
    K = sd["gate"].shape[1]
    shares = np.bincount(route, minlength=K) / len(route)
    diff = softmax(dev.logits[C.ANCHOR]).max(1)
    corr = sd["logits"].argmax(2) == dev.y[None]
    cuts = np.quantile(diff, np.cumsum(shares)[:-1]) if K > 1 else np.array([])
    band = np.searchsorted(cuts, diff, side="right")
    best = max(itertools.permutations(range(K)), key=lambda p: corr[np.array(p)[band], np.arange(len(diff))].mean())
    return dict(K=K, shares=shares.tolist(), cuts=cuts.tolist(), perm=list(best),
                dev_routed=100 * float(corr[route, np.arange(len(route))].mean()),
                dev_diffgate=100 * float(corr[np.array(best)[band], np.arange(len(diff))].mean()))


def load_system(path, mask=None):
    z = np.load(path)
    d = dict(gate=z["gate"].astype(np.float32), logits=z["logits"].astype(np.float32), y=z["labels"], role=z["role"])
    if mask is not None:
        d = {k: v[mask] if k in ("gate", "y", "role") else v[:, mask] for k, v in d.items()}
    return d


# ------------------------------------------------------------------ evaluation of every arm on one set

def evaluate_set(params, bank, systems, costs, batches, with_controls, rng_seed=11):
    T = params["T"]
    lp = np.stack([log_softmax(bank.logits[j], T[j]) for j in range(8)])
    afe = anchor_features(bank, T)
    y = bank.y
    diff = softmax(bank.logits[C.ANCHOR]).max(1)
    edges = np.quantile(diff, np.linspace(0, 1, BINS + 1))
    dbin = quantile_bins(diff, edges)
    bts = {b: streams(bank.n, b) for b in batches}
    arms, preds = {}, {}
    rng = np.random.default_rng(rng_seed)
    for j in range(8):
        c = lp[j].argmax(1) == y
        arms[f"fixed-{C.SHORT[j]}"] = dict(family="fixed", kind="image", members=[j],
                                            by_b=eval_image_arm(c, [j], costs, bts))
    for (kind, S) in params["fusion"]:
        F = fusion_inputs(params, kind, S, lp, afe)
        w = fusion_bag_weights(params, kind, S, F)
        if kind == "static":
            w = np.broadcast_to(w[:1], (bank.n, len(S))).copy()
        c = fused_pred(params, kind, S, lp, afe, w) == y
        name = f"fusion-{kind}-{'+'.join(C.SHORT[j] for j in S)}"
        a = dict(family=f"fusion-{kind}", kind="image", members=list(S), by_b=eval_image_arm(c, list(S), costs, bts))
        if with_controls and kind != "static":
            accs, changed = [], []
            for _ in range(SWAP_REPS):
                src = stratified_shuffle(bank.n, dbin, None, rng)
                accs.append(100 * (fused_pred(params, kind, S, lp, afe, w[src]) == y).mean())
                changed.append(float(np.abs(w[src] - w).sum(1).mean() / 2))
            a["controls"] = dict(swap_acc=float(np.mean(accs)), swap_acc_range=[float(min(accs)), float(max(accs))],
                                 swap_mean_weight_shift=float(np.mean(changed)), acc_all=100 * float(c.mean()))
        arms[name] = a
    # featroute
    options = [[]] + [[j] for j in PARTNERS]
    Qc = [lp[C.ANCHOR].argmax(1) == y] + [fused_pred(params, "static", tuple(sorted((C.ANCHOR, j))), lp, None) == y
                                          for j in PARTNERS]
    Qc = np.stack(Qc)
    P = featroute_scores(params, afe)
    for lam in LAMBDAS:
        a = dict(family="featroute-batch", kind="batch", members=[C.ANCHOR], lam=lam,
                 by_b=eval_batch_arm(Qc, P, options, [C.ANCHOR], costs, bts, lam))
        if with_controls:
            accs = []
            for _ in range(SWAP_REPS // 4):
                src = stratified_shuffle(bank.n, dbin, None, rng)
                accs.append({b: v["acc"] for b, v in eval_batch_arm(Qc, P[:, src], options, [C.ANCHOR], costs,
                                                                     bts, lam).items()})
            a["controls"] = dict(swap_acc={b: float(np.mean([x[b] for x in accs])) for b in batches})
        arms[f"featroute-batch-l{lam}"] = a
        rel = {b: np.array([sum(costs["latency"][b][j] for j in ms) for ms in options]) / costs["latency"][b][C.REF]
               for b in batches}
        # per-image: decision depends on b only through the cost term; use b = 64 costs for the score
        choice = (P - lam * rel[64 if 64 in rel else batches[-1]][:, None]).argmax(0)
        a = dict(family="featroute-image", kind="dispatch", members=[C.ANCHOR], lam=lam,
                 by_b=eval_dispatch_arm(Qc, choice, [C.ANCHOR], costs, bts, dict(options=options)),
                 shares=(np.bincount(choice, minlength=len(options)) / bank.n).tolist())
        if with_controls:
            accs, ch = [], []
            for _ in range(SWAP_REPS):
                src = stratified_shuffle(bank.n, dbin, None, rng)
                accs.append(100 * Qc[choice[src], np.arange(bank.n)].mean()); ch.append((choice[src] != choice).mean())
            a["controls"] = dict(swap_acc=float(np.mean(accs)), swap_changed=float(np.mean(ch)),
                                 acc_all=100 * float(Qc[choice, np.arange(bank.n)].mean()))
        arms[f"featroute-image-l{lam}"] = a
    # trained systems (cost PROXY = MNv3-L until the A40 path is measured)
    for name, sd in systems.items():
        sp = params["systems"][name]
        corr = sd["logits"].argmax(2) == y[None]                    # K x n
        K = corr.shape[0]
        route = sd["gate"].argmax(1)
        proxy = dict(options=[[] for _ in range(K)])
        a = dict(family="system-image", kind="dispatch", members=[C.ANCHOR], cost_proxy="MNv3-L",
                 by_b=eval_dispatch_arm(corr, route, [C.ANCHOR], costs, bts, proxy),
                 shares=(np.bincount(route, minlength=K) / bank.n).tolist(),
                 branch_acc=[100 * float(c.mean()) for c in corr], acc_all=100 * float(corr[route, np.arange(bank.n)].mean()))
        if with_controls and K > 1:
            band = np.searchsorted(np.array(sp["cuts"]), diff, side="right")
            dg = np.array(sp["perm"])[band]
            a["controls"] = dict(diffgate_acc=100 * float(corr[dg, np.arange(bank.n)].mean()),
                                 best_branch_alone=max(a["branch_acc"]),
                                 soft_fusion_acc=100 * float(((softmax(sd["gate"]).T[:, :, None] *
                                                               softmax(sd["logits"])).sum(0).argmax(1) == y).mean()),
                                 swap={})
            for b in (1,) + tuple(batches):
                accs, ch = [], []
                for _ in range(SWAP_REPS):
                    bt = None if b == 1 else bts[b][0]
                    src = stratified_shuffle(bank.n, dbin, bt, rng)
                    sel = np.arange(bank.n) if bt is None else bt.ravel()
                    accs.append(100 * corr[route[src][sel], sel].mean()); ch.append((route[src][sel] != route[sel]).mean())
                a["controls"]["swap"][b] = dict(acc=float(np.mean(accs)), changed=float(np.mean(ch)),
                                                acc_same_images=100 * float(corr[route[sel], sel].mean()))
        arms[f"sys-{name}-image"] = a
        g = softmax(sd["gate"]).T                                    # K x n
        a = dict(family="system-batch", kind="batch", members=[C.ANCHOR], cost_proxy="MNv3-L",
                 by_b=eval_batch_arm(corr, g, [[] for _ in range(K)], [C.ANCHOR], costs, bts, 0.0))
        if with_controls and K > 1:
            # permute whole requests' decisions among requests (equal size): same multiset of branch choices
            ctrl = {}
            for b in batches:
                accs = []
                for bt in bts[b]:
                    ch = g[:, bt].mean(2).argmax(0)
                    accs.append(100 * corr[rng.permutation(ch)[:, None], bt].mean())
                ctrl[b] = float(np.mean(accs))
            a["controls"] = dict(request_permutation_acc=ctrl)
        arms[f"sys-{name}-batch"] = a
    return arms


def lock(arms, batches):
    out = {}
    for b in batches:
        ref = arms[f"fixed-{C.SHORT[C.REF]}"]["by_b"][b]
        for o in C.OBJECTIVES:
            rows = [(n, a["by_b"][b]["acc"], a["by_b"][b]["cost"][o]) for n, a in arms.items()]
            ok = [r for r in rows if r[1] >= ref["acc"] - C.BUDGET_PP - 1e-9]
            budget = min(ok, key=lambda r: (r[2], -r[1]))
            gain = [r for r in rows if r[1] > ref["acc"] + 1e-9 and r[2] < ref["cost"][o]]
            gain = max(gain, key=lambda r: (r[1], -r[2])) if gain else None
            out[f"{b}/{o}"] = dict(
                ref_acc=ref["acc"], ref_cost=ref["cost"][o],
                budget=dict(arm=budget[0], acc=budget[1], cost=budget[2], fallback=budget[0] == "fixed-R101"),
                gain=(dict(arm=gain[0], acc=gain[1], cost=gain[2], fallback=False) if gain else
                      dict(arm="fixed-R101", acc=ref["acc"], cost=ref["cost"][o], fallback=True)))
    return out


# ------------------------------------------------------------------ reports

def best_per_family(arms, b, o):
    fam = {}
    for n, a in arms.items():
        r = a["by_b"][b]
        if a["family"] not in fam or r["acc"] > fam[a["family"]][1]["acc"]:
            fam[a["family"]] = (n, r)
    return fam


def markdown(title, arms, locks, batches, cal_arms=None):
    L = [f"# {title}", ""]
    ref = arms["fixed-R101"]
    L += ["## Locks (chosen on router_calibration 2k)", "",
          "| B | objective | rule | arm | acc | gap vs R101 (pp) | cost saving vs R101 | note |", "|---|---|---|---|---|---|---|---|"]
    for key, lk in locks.items():
        b, o = key.split("/")
        b = int(b)
        for rule in ("budget", "gain"):
            r = lk[rule]
            a = arms[r["arm"]]
            acc = a["by_b"][b]["acc"]; cost = a["by_b"][b]["cost"][o]
            ra, rc = ref["by_b"][b]["acc"], ref["by_b"][b]["cost"][o]
            note = "FALLBACK (no routing claim)" if r["fallback"] else ("cost = MNv3-L proxy" if a.get("cost_proxy") else "")
            L.append(f"| {b} | {o} | {rule} | {r['arm']} | {acc:.2f} | {acc - ra:+.2f} | {100 * (1 - cost / rc):+.1f}% | {note} |")
    L += ["", "## Best arm per family (accuracy; latency saving vs R101 from stage A costs)", ""]
    for b in batches:
        L += [f"### B = {b}", "", "| family | arm | acc | gap | latency saving | energy saving | control |", "|---|---|---|---|---|---|---|"]
        ra = ref["by_b"][b]
        for fam, (n, r) in sorted(best_per_family(arms, b, "latency").items()):
            a = arms[n]
            ctrl = control_text(a, b)
            L.append(f"| {fam} | {n} | {r['acc']:.2f} | {r['acc'] - ra['acc']:+.2f} | "
                     f"{100 * (1 - r['cost']['latency'] / ra['cost']['latency']):+.1f}% | "
                     f"{100 * (1 - r['cost']['energy'] / ra['cost']['energy']):+.1f}% | {ctrl} |")
        L.append("")
    return L


def control_text(a, b):
    c = a.get("controls")
    if not c:
        return ""
    if a["family"].startswith("fusion"):
        return f"swap {c['swap_acc']:.2f} (all {c['acc_all']:.2f}, weight shift {c['swap_mean_weight_shift']:.2f})"
    if a["family"] == "featroute-batch":
        return f"swap {c['swap_acc'][b]:.2f}"
    if a["family"] == "featroute-image":
        return f"swap {c['swap_acc']:.2f} vs {c['acc_all']:.2f}, {100 * c['swap_changed']:.0f}% changed"
    if a["family"] == "system-image":
        s = c["swap"][b]
        return (f"swap {s['acc']:.2f} vs {s['acc_same_images']:.2f} ({100 * s['changed']:.0f}% changed); diff-gate "
                f"{c['diffgate_acc']:.2f}; best branch {c['best_branch_alone']:.2f}; soft {c['soft_fusion_acc']:.2f}")
    if a["family"] == "system-batch":
        return f"request permutation {c['request_permutation_acc'][b]:.2f}"
    return ""


# ------------------------------------------------------------------ phases

def code_hash():
    return C.sha256(Path(__file__))


def phase_groups(args):
    bank = Bank(args.bank / "bank_devcal.npz")
    dev = bank.take(np.isin(bank.role, (0, 1)))
    G = args.groups_k
    S = np.zeros((100, 100))
    for j in (C.REF, C.ANCHOR):
        p = softmax(dev.logits[j])
        for c in range(100):
            S[c] += p[dev.y == c].mean(0)
    S = S + S.T
    np.fill_diagonal(S, 0)
    d = S.sum(1)
    Lsym = np.eye(100) - S / np.sqrt(np.outer(d, d))
    vals, vecs = np.linalg.eigh(Lsym)
    E = vecs[:, :G]
    E = E / np.linalg.norm(E, axis=1, keepdims=True)
    rng = np.random.default_rng(0)
    best = None
    for restart in range(50):                      # balanced k-means (capacity 100/G) in the spectral embedding
        cent = E[rng.choice(100, G, replace=False)]
        for _ in range(50):
            D = ((E[:, None] - cent[None]) ** 2).sum(2)
            assign = np.full(100, -1); cap = np.full(G, 100 // G)
            for flat in np.argsort(D, axis=None):
                c, g = divmod(int(flat), G)
                if assign[c] < 0 and cap[g] > 0:
                    assign[c] = g; cap[g] -= 1
            new = np.stack([E[assign == g].mean(0) for g in range(G)])
            if np.allclose(new, cent):
                break
            cent = new
        within = sum(S[np.ix_(assign == g, assign == g)].sum() for g in range(G))
        if best is None or within > best[0]:
            best = (within, assign.copy())
    assign = best[1]
    total = S.sum()
    out = dict(K=G, group_of_class=assign.tolist(), within_group_confusion_share=float(best[0] / total),
               random_expected_share=float((100 // G - 1) / 99),
               source="soft confusion of R101 + MNv3-L, development 8k (classifier_validation + router_train)",
               bank_sha256=C.sha256(args.bank / "bank_devcal.npz"))
    args.output.mkdir(parents=True, exist_ok=True)
    C.write(args.output / "groups.json", out)
    C.log(event="groups", within=out["within_group_confusion_share"], random=out["random_expected_share"])


def parse_systems(items):
    out = {}
    for s in items or []:
        name, path = s.split("=", 1)
        out[name] = Path(path)
    return out


def phase_calibrate(args):
    torch = _torch()
    out = args.output / "calibration"
    C.require(not (out / "lock.json").exists(), f"{out}/lock.json exists; calibration runs once")
    out.mkdir(parents=True, exist_ok=True)
    bank_p = args.bank / "bank_devcal.npz"
    bank = Bank(bank_p)
    dev_m, cal_m = np.isin(bank.role, (0, 1)), bank.role == 2
    dev, cal = bank.take(dev_m), bank.take(cal_m)
    sys_paths = parse_systems(args.system)
    systems_dev, systems_cal, files = {}, {}, {str(bank_p): C.sha256(bank_p)}
    for name, d in sys_paths.items():
        p = d / "system_devcal.npz"
        z = load_system(p)
        C.require(np.array_equal(z["y"], bank.y) and np.array_equal(z["role"], bank.role), f"{name}: image order differs")
        systems_dev[name] = load_system(p, dev_m); systems_cal[name] = load_system(p, cal_m)
        files[str(p)] = C.sha256(p)
    costs = load_costs(args.stage_a)
    files[str(args.stage_a / "costs_pipeline.json")] = C.sha256(args.stage_a / "costs_pipeline.json")
    params = fit_all(dev, systems_dev)
    torch.save(params, out / "params.pt")
    arms = evaluate_set(params, cal, systems_cal, costs, C.BATCHES, with_controls=True)
    locks = lock(arms, C.BATCHES)
    C.write(out / "arms_cal.json", dict(arms=arms, temperatures=params["T"], systems=params["systems"]))
    lk = dict(phase="calibration", test_evaluated=False, locks=locks, files=files, code_sha256=code_hash(),
              params_sha256=C.sha256(out / "params.pt"), systems={k: str(v) for k, v in sys_paths.items()},
              stage_a=str(args.stage_a), batches=list(C.BATCHES), budget_pp=C.BUDGET_PP)
    C.write(out / "lock.json", lk)
    C.write_md(out / "calibration.md", markdown("Complementary experts: CALIBRATION (router_calibration 2k)", arms, locks, C.BATCHES))
    C.log(event="locked", locks={k: (v["budget"]["arm"], v["gain"]["arm"]) for k, v in locks.items()})


def phase_heldout(args):
    torch = _torch()
    cal_dir, out = args.output / "calibration", args.output / "heldout"
    lk = json.loads((cal_dir / "lock.json").read_text())
    C.require(lk["phase"] == "calibration" and lk["test_evaluated"] is False, "Not a calibration lock")
    for path, digest in lk["files"].items():
        C.require(C.sha256(path) == digest, f"Locked input changed: {path}")
    C.require(lk["code_sha256"] == code_hash(), "cx_offline.py changed since the lock")
    C.require(C.sha256(cal_dir / "params.pt") == lk["params_sha256"], "params.pt changed since the lock")
    C.require(not (out / "heldout.json").exists(), "held-out already evaluated")
    out.mkdir(parents=True, exist_ok=True)
    params = torch.load(cal_dir / "params.pt", weights_only=False)
    costs = load_costs(Path(lk["stage_a"]))
    test = Bank(args.bank / "bank_test.npz")
    systems = {n: load_system(Path(p) / "system_test.npz") for n, p in lk["systems"].items()}
    for n, s in systems.items():
        C.require(np.array_equal(s["y"], test.y), f"{n}: test order differs")
    arms = evaluate_set(params, test, systems, costs, C.BATCHES, with_controls=True)
    rng = np.random.default_rng(3)
    ref_correct = (log_softmax(test.logits[C.REF]).argmax(1) == test.y)
    res = dict(phase="heldout", note="Official CIFAR-100 test 10k: a follow-up comparison (seen before), run once "
               "against the calibration lock. Costs: stage A A40 per-model costs (systems: MNv3-L proxy).",
               locks=lk["locks"], arms=arms, files={str(args.bank / "bank_test.npz"): C.sha256(args.bank / "bank_test.npz")})
    C.write(out / "heldout.json", res)
    C.write_md(out / "heldout.md", markdown("Complementary experts: HELD-OUT test 10k (follow-up comparison)",
                                            arms, lk["locks"], C.BATCHES))
    C.log(event="heldout_done")


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--phase", choices=("groups", "calibrate", "heldout"), required=True)
    p.add_argument("--bank", type=Path, required=True, help="directory with bank_devcal.npz / bank_test.npz")
    p.add_argument("--stage-a", type=Path, default=None, help="a40_engines_v1 (costs_pipeline.json)")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--system", action="append", help="name=dir with system_devcal.npz (repeatable)")
    p.add_argument("--groups-k", type=int, default=4)
    a = p.parse_args(argv)
    if a.phase == "calibrate":
        C.require(a.stage_a is not None, "--stage-a required")
    {"groups": phase_groups, "calibrate": phase_calibrate, "heldout": phase_heldout}[a.phase](a)


if __name__ == "__main__":
    main()
