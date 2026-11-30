"""Evolutionary search for a batch-level router (pure numpy core; torch is optional and only speeds up fitness).

The policy is one linear layer on batch-pooled router features: for a request of B images with router
features F (B x 128), z = (F - mean) @ P.T (PCA to k dims, fitted on development images),
pooled = [mean_B z] (or [mean_B z, std_B z]), s = (pooled - mu_B) / sd_B and the request goes, whole, to
classifier argmax_j (W s + b)_j. P and the standardization are fixed linear maps, so the policy is still
a single FC layer on the pooled 128-d features; the search only sees the k-dim view to keep the genome small.

Fitness (minimized) is the real batch objective on development requests: mean measured A40 cost of the
chosen classifier (relative to fixed ResNet101 at that batch size) plus a hard penalty per pp of accuracy
below ResNet101 beyond an allowance m. It is not differentiable (argmax), hence evolution: CMA-ES
(Hansen 2016 tutorial, full covariance) or a plain GA (tournament, uniform crossover, Gaussian mutation,
elitism). Both start from the genome that always picks ResNet101, which is feasible by construction.
"""
from __future__ import annotations

import math

import numpy as np

PENALTY_PER_PP = 1.0      # one pp below the allowance costs as much as running ResNet101 once more
ACC_TIEBREAK = 1e-3       # among equal cost, prefer higher accuracy


def pool(z, bt, stat):
    """z: n x k projected features; bt: nb x B indices. Returns nb x k (mean) or nb x 2k (mean, std)."""
    zb = z[bt]                                   # nb x B x k
    parts = [zb.mean(1)]
    if stat == "meanstd":
        parts.append(zb.std(1))
    return np.concatenate(parts, 1)


def batch_accuracy(correct, bt):
    """correct: m x n bool. Returns nb x m: accuracy of each classifier on each request."""
    return correct[:, bt].mean(2).T


def init_genome(m, d, ref):
    """W = 0, b = e_ref: always ResNet101."""
    th = np.zeros(m * (d + 1))
    th[m * d + ref] = 1.0
    return th


def split_genome(th, m, d):
    th = np.asarray(th)
    return th[..., :m * d].reshape(th.shape[:-1] + (m, d)), th[..., m * d:]


class Problem:
    """Batch objective on a fixed set of development requests.
    S: nb x d standardized pooled inputs; A: nb x m request accuracy; cost: m (relative to ResNet101)."""

    def __init__(self, S, A, cost, ref, allowance_pp, device=None):
        self.m, self.d = A.shape[1], S.shape[1]
        self.ref, self.allow = ref, allowance_pp
        self.ref_acc = float(A[:, ref].mean())
        self.cost = np.asarray(cost, float)
        self.torch = None
        if device is not None:
            import torch
            self.torch = torch
            self.dev = device
            self.S = torch.as_tensor(S, dtype=torch.float32, device=device)
            self.A = torch.as_tensor(A, dtype=torch.float32, device=device)
            self.C = torch.as_tensor(self.cost, dtype=torch.float32, device=device)
        else:
            self.S, self.A, self.C = np.asarray(S, np.float32), np.asarray(A, np.float32), self.cost

    def choices(self, thetas):
        """thetas: p x D -> p x nb chosen classifier per request."""
        W, b = split_genome(np.atleast_2d(thetas), self.m, self.d)
        if self.torch is not None:
            t = self.torch
            W = t.as_tensor(W, dtype=t.float32, device=self.dev); b = t.as_tensor(b, dtype=t.float32, device=self.dev)
            return t.einsum("nd,pmd->pnm", self.S, W).add_(b[:, None, :]).argmax(2)
        return (np.einsum("nd,pmd->pnm", self.S, W) + b[:, None, :]).argmax(2)

    def evaluate(self, thetas):
        """Returns fitness (p), accuracy gap vs ResNet101 in pp (p), relative cost (p)."""
        ch = self.choices(thetas)
        if self.torch is not None:
            t = self.torch
            acc = t.gather(self.A, 1, ch.T).mean(0)              # A: nb x m; ch.T: nb x p
            cost = self.C[ch].mean(1)
            acc, cost = acc.double().cpu().numpy(), cost.double().cpu().numpy()
        else:
            acc = np.take_along_axis(self.A, ch.T, 1).mean(0)
            cost = self.C[ch].mean(1)
        gap = 100 * (acc - self.ref_acc)
        fit = cost + PENALTY_PER_PP * np.maximum(0.0, -gap - self.allow) - ACC_TIEBREAK * gap
        return fit, gap, cost

    def shares(self, theta):
        ch = self.choices(theta[None])[0]
        ch = ch.cpu().numpy() if self.torch is not None else ch
        return np.bincount(ch, minlength=self.m) / len(ch)


def cmaes(fun, x0, sigma0, generations, popsize=None, seed=0):
    """Minimal (mu/mu_w, lambda) CMA-ES. fun: p x D -> p fitness. Returns (best x, best f, history)."""
    rng = np.random.default_rng(seed)
    n = len(x0)
    lam = popsize or 4 + int(3 * math.log(n))
    mu = lam // 2
    w = math.log(mu + 0.5) - np.log(np.arange(1, mu + 1)); w /= w.sum()
    mueff = 1 / (w ** 2).sum()
    cc = (4 + mueff / n) / (n + 4 + 2 * mueff / n)
    cs = (mueff + 2) / (n + mueff + 5)
    c1 = 2 / ((n + 1.3) ** 2 + mueff)
    cmu = min(1 - c1, 2 * (mueff - 2 + 1 / mueff) / ((n + 2) ** 2 + mueff))
    damps = 1 + 2 * max(0, math.sqrt((mueff - 1) / (n + 1)) - 1) + cs
    chin = math.sqrt(n) * (1 - 1 / (4 * n) + 1 / (21 * n ** 2))
    m_, sigma = np.array(x0, float), float(sigma0)
    pc, ps = np.zeros(n), np.zeros(n)
    B, D, C = np.eye(n), np.ones(n), np.eye(n)
    invsqrtC = np.eye(n)
    eigen_every = max(1, int(lam / (c1 + cmu) / n / 10))
    best_x, best_f = m_.copy(), float(fun(m_[None])[0])
    hist = []
    for g in range(generations):
        zs = rng.standard_normal((lam, n))
        ys = (zs * D) @ B.T
        xs = m_ + sigma * ys
        f = np.asarray(fun(xs), float)
        order = np.argsort(f, kind="stable")
        if f[order[0]] < best_f:
            best_f, best_x = float(f[order[0]]), xs[order[0]].copy()
        hist.append(float(f[order[0]]))
        old = m_
        m_ = w @ xs[order[:mu]]
        y = (m_ - old) / sigma
        ps = (1 - cs) * ps + math.sqrt(cs * (2 - cs) * mueff) * (invsqrtC @ y)
        hsig = np.linalg.norm(ps) / math.sqrt(1 - (1 - cs) ** (2 * (g + 1))) / chin < 1.4 + 2 / (n + 1)
        pc = (1 - cc) * pc + hsig * math.sqrt(cc * (2 - cc) * mueff) * y
        yk = (xs[order[:mu]] - old) / sigma
        C = ((1 - c1 - cmu) * C + c1 * (np.outer(pc, pc) + (1 - hsig) * cc * (2 - cc) * C)
             + cmu * (yk.T * w) @ yk)
        sigma *= math.exp((cs / damps) * (np.linalg.norm(ps) / chin - 1))
        sigma = min(sigma, 1e3 * sigma0)
        if g % eigen_every == 0:
            C = np.triu(C) + np.triu(C, 1).T
            ev, B = np.linalg.eigh(C)
            D = np.sqrt(np.maximum(ev, 1e-20))
            invsqrtC = (B / D) @ B.T
    return best_x, best_f, hist


def ga(fun, x0, sigma0, generations, popsize=64, elite=4, tournament=3, seed=0):
    """Plain real-coded GA: elitism, tournament selection, uniform crossover, Gaussian mutation
    (sigma decays linearly to 10%). Generation 0 = x0 plus mutants of it."""
    rng = np.random.default_rng(seed)
    n = len(x0)
    pop = x0 + sigma0 * rng.standard_normal((popsize, n)); pop[0] = x0
    f = np.asarray(fun(pop), float)
    best = int(np.argmin(f)); best_x, best_f = pop[best].copy(), float(f[best])
    hist = []
    for g in range(generations):
        sig = sigma0 * (1 - 0.9 * g / max(generations - 1, 1))
        order = np.argsort(f, kind="stable")
        kids = [pop[i] for i in order[:elite]]
        while len(kids) < popsize:
            a = min(rng.integers(0, popsize, tournament), key=lambda i: f[i])
            b = min(rng.integers(0, popsize, tournament), key=lambda i: f[i])
            mask = rng.random(n) < 0.5
            child = np.where(mask, pop[a], pop[b]) + sig * rng.standard_normal(n) * (rng.random(n) < 0.2)
            kids.append(child)
        pop = np.stack(kids)
        f = np.asarray(fun(pop), float)
        i = int(np.argmin(f))
        if f[i] < best_f:
            best_f, best_x = float(f[i]), pop[i].copy()
        hist.append(best_f)
    return best_x, best_f, hist


def training_requests(n, b, rng, target_batches=16000, max_partitions=256):
    """Repeated random partitions of the n development images into requests of b (b = 1: one partition)."""
    reps = 1 if b == 1 else int(min(max_partitions, max(4, math.ceil(target_batches * b / n))))
    return np.concatenate([rng.permutation(n)[: (n // b) * b].reshape(-1, b) for _ in range(reps)])


def policy_choice(pol, feats, bt):
    """Choice per request for a locked policy (numpy, same math as the GPU serving path).
    pol: dict(pca_mean, pca, stat, mu, sd, W, b). feats: n x 128; bt: nb x B."""
    z = (feats - np.asarray(pol["pca_mean"])) @ np.asarray(pol["pca"]).T
    s = (pool(z, bt, pol["stat"]) - np.asarray(pol["mu"])) / np.asarray(pol["sd"])
    return (s @ np.asarray(pol["W"]).T + np.asarray(pol["b"])).argmax(1)


# ------------------------------------------------------------------ PERTINENCE-style: GA over the loss, FC by gradient descent
#
# PERTINENCE (Fig. 5) evolves loss weighting schemes and penalties; the FC layer on the frozen feature extractor
# is trained by gradient descent with that loss; fitness is (accuracy, cost) on a validation split and the
# non-dominated solutions form a Pareto front. Here the cost is the measured A40 cost per batch size, the
# decision is one classifier per request, and the weighting schemes are batch-level analogues (not the
# paper's exact INS/ENS/ISNS definitions):
#   0 uniform         every request counts the same
#   1 hard-weighted   requests where the cheapest classifier is far below ResNet101 count more (protect accuracy)
#   2 easy-weighted   requests where some cheaper classifier matches ResNet101 count more (find savings)
# Genes: log10 cost weight, log10 accuracy-shortfall penalty, allowance (pp), log10 softmax temperature,
# log10 L2, scheme, log10 scheme strength.

GENE_LO = np.array([-2.0, -1.0, 0.0, -1.0, -5.0, 0.0, -1.0])
GENE_HI = np.array([1.0, 2.0, 1.0, 0.5, -1.0, 2.999, 1.0])


def random_genes(rng, k):
    return GENE_LO + (GENE_HI - GENE_LO) * rng.random((k, len(GENE_LO)))


def request_weights(A, cost, ref, scheme, strength):
    if scheme == 0:
        return np.ones(len(A))
    cheaper = np.asarray(cost) < cost[ref] - 1e-12
    if scheme == 1:
        return 1 + strength * np.maximum(0.0, A[:, ref] - A[:, cheaper].min(1)) * 10
    return 1 + strength * (A[:, cheaper] >= A[:, [ref]] - 1e-12).any(1)


def train_head(S, A, cost, ref, genes, steps=300, lr=0.05, seed=0):
    """FC layer (m x d + m) trained by Adam on a differentiable batch loss:
    p = softmax((W s + b) / T) per request; loss = mean_w[ sum_j p_j (c * cost_j - A_j) ]
    + pen * relu(ref_acc - E[acc] - allow) + l2 |W|^2, with E[acc] the weighted expected accuracy in pp.
    Returns the genome (same layout as the evolved policies; argmax is invariant to T)."""
    c_w, pen, allow, T, l2 = 10 ** genes[0], 10 ** genes[1], genes[2], 10 ** genes[3], 10 ** genes[4]
    scheme, strength = int(genes[5]), 10 ** genes[6]
    n, d = S.shape
    m = A.shape[1]
    w = request_weights(A, cost, ref, scheme, strength); w = w / w.sum()
    G = c_w * np.asarray(cost)[None] - A                            # per-request per-classifier loss
    ref_acc = float(A[:, ref].mean())
    rng = np.random.default_rng(seed)
    W = 0.01 * rng.standard_normal((m, d)); b = np.zeros(m); b[ref] = 1.0
    mW, vW, mb, vb = 0 * W, 0 * W, 0 * b, 0 * b
    for t in range(1, steps + 1):
        z = (S @ W.T + b) / T
        z -= z.max(1, keepdims=True)
        p = np.exp(z); p /= p.sum(1, keepdims=True)
        eacc = float((w[:, None] * p * A).sum())                      # weighted expected accuracy (0..1)
        short = 100 * (ref_acc - eacc) - allow
        g = G - (pen * 100 * A if short > 0 else 0)                   # d loss / d p (per request, before weights)
        gz = w[:, None] * p * (g - (p * g).sum(1, keepdims=True)) / T
        gW, gb = gz.T @ S + 2 * l2 * W, gz.sum(0)
        for P_, g_, m_, v_ in ((W, gW, mW, vW), (b, gb, mb, vb)):
            m_ *= 0.9; m_ += 0.1 * g_; v_ *= 0.999; v_ += 0.001 * g_ ** 2
            P_ -= lr * (m_ / (1 - 0.9 ** t)) / (np.sqrt(v_ / (1 - 0.999 ** t)) + 1e-8)
    return np.concatenate([W.ravel(), b])


def nondominated(cost, gap):
    """Indices of the Pareto front: minimize cost, maximize gap."""
    cost, gap = np.asarray(cost), np.asarray(gap)
    keep = []
    for i in range(len(cost)):
        dom = (cost <= cost[i]) & (gap >= gap[i]) & ((cost < cost[i]) | (gap > gap[i]))
        if not dom.any():
            keep.append(i)
    return keep


def pareto_rank(cost, gap):
    rank = np.full(len(cost), -1)
    left = np.arange(len(cost)); r = 0
    while len(left):
        f = left[nondominated(np.asarray(cost)[left], np.asarray(gap)[left])]
        rank[f] = r; left = np.setdiff1d(left, f); r += 1
    return rank


def pertinence_ga(S_train, A_train, S_fit, A_fit, cost, ref, popsize=12, generations=8, steps=300, seed=0):
    """GA over loss genes; each individual trains the FC head on (S_train, A_train) and is scored on the
    separate fitness requests (S_fit, A_fit): (relative cost, accuracy gap vs ResNet101 in pp). Selection by
    Pareto rank (binary tournament), blend crossover, Gaussian mutation, elitism of the current front.
    Returns the archive (every evaluated individual) and the indices of its final Pareto front."""
    rng = np.random.default_rng(seed)
    m, d = A_train.shape[1], S_train.shape[1]
    fit_prob = Problem(S_fit, A_fit, cost, ref, 0.0)
    archive = []

    def score(genes):
        th = train_head(S_train, A_train, cost, ref, genes, steps=steps, seed=int(rng.integers(1 << 31)))
        _, gap, rc = fit_prob.evaluate(th[None])
        archive.append(dict(genes=genes.tolist(), theta=th, gap_pp=float(gap[0]), rel_cost=float(rc[0])))
        return float(rc[0]), float(gap[0])

    pop = random_genes(rng, popsize)
    pop[0] = [-2.0, 2.0, 0.0, 0.0, -4.0, 0.0, 0.0]                 # near "always ResNet101" anchor
    sc = np.array([score(g) for g in pop])
    span = GENE_HI - GENE_LO
    for _ in range(generations - 1):
        rank = pareto_rank(sc[:, 0], sc[:, 1])
        elite = [i for i in np.argsort(rank, kind="stable")[: max(2, popsize // 4)]]
        kids = [pop[i] for i in elite]
        while len(kids) < popsize:
            a, b_ = (min(rng.integers(0, popsize, 2), key=lambda i: rank[i]) for _ in range(2))
            u = rng.random(len(span))
            child = u * pop[a] + (1 - u) * pop[b_] + 0.1 * span * rng.standard_normal(len(span)) * (rng.random(len(span)) < 0.3)
            kids.append(np.clip(child, GENE_LO, GENE_HI))
        new = np.stack(kids)
        new_sc = np.array([sc[elite[i]] if i < len(elite) else score(g) for i, g in enumerate(new)])
        pop, sc = new, new_sc
    front = nondominated([a["rel_cost"] for a in archive], [a["gap_pp"] for a in archive])
    return archive, front
