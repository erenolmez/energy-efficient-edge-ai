"""Model-response metric-embedding router on the 9-model bank (PC), routers_v2.py protocol.

Bank (9): eight 128 px HPC checkpoints + MobileViT-S (index 8, cost ESTIMATED from the PC latency ratio, as in
routers_v2.py). Reference / fallback = ResNet101.

Fingerprint of a development image: y(x) = [correct_m(x)]_{m<9}. Distance d_ij = sum_m w_m |y_m(i) - y_m(j)| / sum_m w_m,
plain (w = 1) or cost-weighted (w_m = rescue rate of model m over R101, P(m right, R101 wrong) on dev 8k, scaled to mean 1
over the eight non-reference models; w_R101 = 1).

Router = frozen saved features (ResNet8x2 128-d or TinyCNN 48-d, class-pretrained on classifier_train 40k, plus max
softmax) -> MLP trunk (in -> 128 -> 32 = embedding z) -> linear policy head (9 correctness logits). The CNN backbones are
NOT fine-tuned; only the trunk and head are trained, on the saved features.
  L = L_utility (BCE of the 9 correctness logits) + alpha * L_metric, alpha in {0, 0.1, 1}.
  L_metric variants: reg (||z_i - z_j|| - d_ij)^2 over all pairs in the batch (plain d, or cost-weighted d),
                     trip (triplet: anchor, positive = identical fingerprint, negative = different fingerprint, margin d_an),
                     supcon (supervised contrastive on L2-normalised z, labels = fingerprint pattern, T = 0.1).
  alpha = 0 is the plain correctness-head control (same architecture, same z bottleneck).
Policy (as the direct correctness router): S[i, m] = p_m(i) - p_R101(i) + 1, threshold t = 1 - delta; per image cheapest
model with S >= t ('sub', per-model sub-batches) or one model per request on the batch-mean S ('batch', B >= 8).
Everything else (calibration lock on router_calibration 2k, cheapest within 1 pp of R101, fixed models and the MNv3-L->R101
cascade family compete, fallback reported as fallback, router cost included, test follow-up, shuffle / random-mix /
matched-cascade controls) is routers_v2.py unchanged. Heads: dev 8k, 15% early-stopping holdout (total loss), seed 42.
Stages: heads, calibrate, diag, test, report.
"""
from __future__ import annotations

import json
import shutil
import sys

import numpy as np

from pc_tests import routers_v2 as R2

OUT = R2.ART / "cluster_routers" / "metric_embedding" / "routers"
R2.OUT = OUT
R2.BACKBONES = ("r8w2", "tiny")
BBS = R2.BACKBONES
N, REF = R2.N, R2.REF
ALPHAS = (0.1, 1.0)
DIST_VARIANTS = ("reg-plain", "reg-cost", "trip", "supcon")
SEEDS = (42, 43, 44)
NCLUST = 8


def variants():
    v = [("M-ctrl", None, 0.0)]
    for kind in DIST_VARIANTS:
        for a in ALPHAS:
            v.append((f"M-{kind}-a{a:g}", kind, a))
    return v


# ------------------------------------------------------------------ fingerprint distances

def rescue_weights(Cdev):
    u = np.array([(Cdev[m] & ~Cdev[REF]).mean() for m in range(N)])
    nr = [m for m in range(N) if m != REF]
    w = u / u[nr].mean()
    w[REF] = 1.0
    return w


def pair_dist(Y, w):
    """Y: (n, 9) float tensor -> (n, n) weighted mean absolute difference."""
    import torch
    return (torch.abs(Y[:, None, :] - Y[None, :, :]) * w).sum(2) / w.sum()


# ------------------------------------------------------------------ model

def make_net(dim, emb=32, hidden=128):
    import torch
    from torch import nn

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.register_buffer("mu", torch.zeros(dim + 1)); self.register_buffer("sd", torch.ones(dim + 1))
            self.trunk = nn.Sequential(nn.Linear(dim + 1, hidden), nn.ReLU(), nn.Linear(hidden, emb))
            self.head = nn.Linear(emb, N)

        def forward(self, x):
            z = self.trunk((x - self.mu) / self.sd)
            return z, self.head(z)

    return Net()


def metric_loss(kind, z, Y, w_plain, w_cost, gen):
    import torch
    import torch.nn.functional as F
    n = len(z)
    if kind in ("reg-plain", "reg-cost"):
        d = pair_dist(Y, w_cost if kind == "reg-cost" else w_plain)
        e = torch.cdist(z, z)
        iu = torch.triu_indices(n, n, 1, device=z.device)
        return ((e[iu[0], iu[1]] - d[iu[0], iu[1]]) ** 2).mean()
    pat = (Y * (2 ** torch.arange(N, device=z.device))).sum(1).long()
    same = pat[:, None] == pat[None, :]
    eye = torch.eye(n, dtype=torch.bool, device=z.device)
    if kind == "trip":
        d = pair_dist(Y, w_plain)
        pos, neg = same & ~eye, ~same
        ok = pos.any(1) & neg.any(1)
        if not ok.any():
            return z.sum() * 0
        ip = torch.multinomial(pos[ok].float(), 1, generator=gen)[:, 0]
        ineg = torch.multinomial(neg[ok].float(), 1, generator=gen)[:, 0]
        a = torch.arange(n, device=z.device)[ok]
        dap, dan = (z[a] - z[ip]).norm(dim=1), (z[a] - z[ineg]).norm(dim=1)
        return F.relu(dap - dan + d[a, ineg]).mean()
    # supcon on normalised embeddings
    zn = F.normalize(z, dim=1)
    s = (zn @ zn.T) / 0.1
    s = s.masked_fill(eye, -1e9)
    logp = s - torch.logsumexp(s, 1, keepdim=True)
    pos = same & ~eye
    ok = pos.any(1)
    if not ok.any():
        return z.sum() * 0
    return -((logp * pos).sum(1)[ok] / pos.sum(1)[ok]).mean()


def train_head(f, c, Cdev, dev_mask, kind, alpha, w_plain, w_cost, seed=42, epochs=300, patience=30):
    import torch
    import torch.nn.functional as F
    torch.manual_seed(seed)
    gen = torch.Generator(device="cuda"); gen.manual_seed(seed)
    x = torch.as_tensor(np.concatenate([f, c[:, None]], 1)[dev_mask], dtype=torch.float32, device="cuda")
    Y = torch.as_tensor(Cdev[:, dev_mask].T.astype(np.float32), device="cuda")
    wp, wc = torch.as_tensor(w_plain, dtype=torch.float32, device="cuda"), torch.as_tensor(w_cost, dtype=torch.float32, device="cuda")
    perm = np.random.default_rng(seed).permutation(len(x))
    nv = int(0.15 * len(x))
    va, tr = torch.as_tensor(perm[:nv], device="cuda"), torch.as_tensor(perm[nv:], device="cuda")
    net = make_net(f.shape[1]).cuda()
    net.mu.copy_(x[tr].mean(0)); net.sd.copy_(x[tr].std(0).clamp_min(1e-6))
    opt = torch.optim.Adam(net.parameters(), lr=1e-3, weight_decay=1e-4)

    def loss(ix, g):
        z, o = net(x[ix])
        lu = F.binary_cross_entropy_with_logits(o, Y[ix])
        lm = metric_loss(kind, z, Y[ix], wp, wc, g) if (kind and alpha > 0) else torch.zeros((), device="cuda")
        return lu + alpha * lm, lu, lm

    best = (float("inf"), 0, None, None)
    for ep in range(epochs):
        net.train()
        for idx in tr[torch.randperm(len(tr), device="cuda")].split(512):
            if len(idx) < 8:
                continue
            l, _, _ = loss(idx, gen)
            opt.zero_grad(set_to_none=True); l.backward(); opt.step()
        net.eval()
        with torch.no_grad():
            g2 = torch.Generator(device="cuda"); g2.manual_seed(0)
            v, lu, lm = [float(t) for t in loss(va, g2)]
        if v < best[0]:
            best = (v, ep + 1, {k: t.detach().clone() for k, t in net.state_dict().items()}, (lu, lm))
        elif ep + 1 - best[1] >= patience:
            break
    net.load_state_dict(best[2])
    return net.eval(), dict(val_loss=best[0], val_utility=best[3][0], val_metric=best[3][1], best_epoch=best[1],
                            train_images=int(len(tr)), holdout_images=nv)


def apply_net(net, f, c, norm):
    import torch
    with torch.no_grad():
        x = torch.as_tensor(np.concatenate([f, c[:, None]], 1), dtype=torch.float32, device="cuda")
        z, o = net(x)
        if norm:
            z = torch.nn.functional.normalize(z, dim=1)
        return z.cpu().numpy(), o.sigmoid().cpu().numpy()


def scores_from_p(p):
    return p - p[:, [REF]] + 1


# ------------------------------------------------------------------ stages

def st_heads(D):
    import torch
    Cdev = D.correct["dev"]
    dev_mask = D.role == 0
    w_plain = np.ones(N)
    w_cost = rescue_weights(Cdev[:, D.dev])
    meta = dict(weights_cost={R2.NAMES[m]: float(w_cost[m]) for m in range(N)}, heads={})
    (OUT / "heads").mkdir(parents=True, exist_ok=True)
    for bb in BBS:
        f, c = D.feats(bb, "dev")
        scores = {}
        for name, kind, a in variants():
            net, info = train_head(f, c, Cdev, dev_mask, kind, a, w_plain, w_cost)
            _, p = apply_net(net, f, c, kind == "supcon")
            scores[name] = scores_from_p(p)
            meta["heads"][f"{bb}/{name}"] = info
            torch.save(dict(state={k: v.cpu() for k, v in net.state_dict().items()}, dim=f.shape[1],
                            norm=(kind == "supcon")), OUT / "heads" / f"{bb}_{name}.pt")
            print(bb, name, info, flush=True)
        np.savez_compressed(OUT / "heads" / f"scores_{bb}_dev.npz", **scores)
    R2.jdump(OUT / "heads" / "heads.json", meta)


def test_scores(D):
    import torch
    out = {}
    for bb in BBS:
        f, c = D.feats(bb, "test")
        out[bb] = {}
        for name, _, _ in variants():
            ck = torch.load(OUT / "heads" / f"{bb}_{name}.pt", map_location="cpu", weights_only=False)
            net = make_net(ck["dim"]); net.load_state_dict(ck["state"])
            out[bb][name] = scores_from_p(apply_net(net.cuda().eval(), f, c, ck["norm"])[1])
    return out


def kmeans(X, k, seed=0, iters=100):
    rng = np.random.default_rng(seed)
    C = X[rng.choice(len(X), k, replace=False)].astype(float)
    for _ in range(iters):
        a = ((X[:, None, :] - C[None]) ** 2).sum(2).argmin(1)
        Cn = np.stack([X[a == j].mean(0) if (a == j).any() else C[j] for j in range(k)])
        if np.allclose(Cn, C):
            break
        C = Cn
    return C


def auroc(y, s):
    y = np.asarray(y).astype(bool)
    if y.all() or (~y).all():
        return float("nan")
    r = np.argsort(np.argsort(s, kind="stable"), kind="stable") + 1.0
    # average ranks for ties
    u, inv, cnt = np.unique(s, return_inverse=True, return_counts=True)
    if len(u) < len(s):
        csum = np.cumsum(cnt)
        r = (csum - (cnt - 1) / 2.0)[inv]
    n1, n0 = y.sum(), (~y).sum()
    return float((r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def st_diag(D):
    """Calibration-2k diagnostics for every head, seeds 42-44 (locks use seed 42)."""
    Cdev, Ccal = D.correct["dev"][:, D.dev], D.correct["dev"][:, D.cal]
    dev_mask = D.role == 0
    w_plain = np.ones(N)
    w_cost = rescue_weights(Cdev)
    Fd, Fc = Cdev.T.astype(float), Ccal.T.astype(float)
    cent = kmeans(Fd, NCLUST)
    cl_dev = ((Fd[:, None] - cent[None]) ** 2).sum(2).argmin(1)
    cl_cal = ((Fc[:, None] - cent[None]) ** 2).sum(2).argmin(1)
    major = float((cl_cal == np.bincount(cl_dev).argmax()).mean())
    rng = np.random.default_rng(5)
    ia, ib = rng.integers(0, len(Fc), 200000), rng.integers(0, len(Fc), 200000)
    keep = ia != ib
    ia, ib = ia[keep], ib[keep]
    dp = (np.abs(Fc[ia] - Fc[ib]) * w_plain).sum(1) / w_plain.sum()
    dc = (np.abs(Fc[ia] - Fc[ib]) * w_cost).sum(1) / w_cost.sum()
    rows = []
    for bb in BBS:
        f_all, c_all = D.feats(bb, "dev")
        for name, kind, a in variants():
            for seed in SEEDS:
                net, _ = train_head(f_all, c_all, D.correct["dev"], dev_mask, kind, a, w_plain, w_cost, seed=seed)
                z, p = apply_net(net, f_all, c_all, kind == "supcon")
                zc, pc = z[D.cal], p[D.cal]
                zd = z[D.dev]
                ez = np.linalg.norm(zc[ia] - zc[ib], axis=1)
                ep = np.abs(pc[ia] - pc[ib]).mean(1)
                # kNN in z-space (k = 25) to dev images -> dev-fingerprint cluster
                dm = (zc ** 2).sum(1)[:, None] + (zd ** 2).sum(1)[None] - 2 * zc @ zd.T
                nn = np.argpartition(dm, 25, axis=1)[:, :25]
                knn = np.array([np.bincount(cl_dev[r], minlength=NCLUST).argmax() for r in nn])
                hp = ((pc[:, None, :] - cent[None]) ** 2).sum(2).argmin(1)
                rows.append(dict(
                    backbone=bb, head=name, seed=seed,
                    r_z_plain=float(np.corrcoef(ez, dp)[0, 1]), r_z_cost=float(np.corrcoef(ez, dc)[0, 1]),
                    r_p_plain=float(np.corrcoef(ep, dp)[0, 1]),
                    brier=[float(((pc[:, m] - Ccal[m]) ** 2).mean()) for m in range(N)],
                    auroc=[auroc(Ccal[m], pc[:, m]) for m in range(N)],
                    cluster_acc_head=100 * float((hp == cl_cal).mean()), cluster_acc_knn=100 * float((knn == cl_cal).mean()),
                    cluster_majority=100 * major))
            print("diag", bb, name, flush=True)
    R2.jdump(OUT / "diag.json", dict(note="calibration 2k, 200k random pairs; k-means K=8 on dev fingerprints",
                                     cluster_sizes_dev=np.bincount(cl_dev, minlength=NCLUST).tolist(), rows=rows))


def main():
    for d in ("heads", "calibration", "test"):
        (OUT / d).mkdir(parents=True, exist_ok=True)
    rc = OUT / "router_cost.json"
    if not rc.exists():
        shutil.copy(R2.ART / "cluster_routers/v2/routers/router_cost.json", rc)
    R2.test_scores = test_scores
    sts = sys.argv[1:] or ["heads", "calibrate", "diag", "test", "report"]
    for st in sts:
        D = R2.Data()
        if st == "heads":
            st_heads(D)
        elif st == "calibrate":
            R2.st_calibrate(D)
        elif st == "diag":
            st_diag(D)
        elif st == "test":
            if not (OUT / "calibration" / "lock.json").exists():
                sys.exit("no calibration lock")
            R2.st_test(D)
        elif st == "report":
            from pc_tests import metric_embedding_report as MR
            MR.report(D, OUT)
        print("done", st, flush=True)


if __name__ == "__main__":
    main()
