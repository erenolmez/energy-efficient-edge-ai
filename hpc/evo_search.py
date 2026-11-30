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
