"""New arms on the 12-model bank, B1 per image (see b1_bank12.py for bank, costs, protocol).

(a) exact expected-reward policy (BlockDrop-style, no sampling): pi = softmax(head(h(x))) over a model pool,
    loss = -mean_i sum_m pi_m R_m(x_i), offline reward from measured correctness:
      R1: y_m - lambda * c~_m          (lambda grid chosen on a 3-fold cross-fit of dev 8k)
      R2: 1 - c~_m^2 if m correct else -gamma   (gamma in {0.5, 1, 2})
    c~ = normalised measured A40 cost.  'C' arm: c~ = energy_m / energy_R101 (cost-blind to the lock objective, router charge not in the
    reward); 'F' arm (hardware-aware): c~ = (router charge + cost_m) / cost_R101 of the lock objective, trained per objective.
    At B1 the charge is a constant offset of c~, so F differs from C only through latency-vs-energy and the +0.14 offset in R2 (where
    the offset enters the square).  Inference: argmax pi, or the reference model if max pi < tau (tau grid, locked on calibration).
    Same exact-expectation arm as 'exact' in b1_literature.py (9-model PC costs, frozen features) except: 12 models, A40 costs,
    R2 reward, tau variant, pools; trunk is the frozen ResNet8x2 feature MLP (end-to-end fine-tuning of the trunk is not run: the PC torch
    build is CPU-only).
(b) complementarity pools (fit on dev 8k): gain-greedy and cost-aware greedy of sizes 2/3/5 (reference always in the pool), Taylor rule
    (most-often-optimal first, then most remaining errors fixed, stop when the gain < 0.5 pp, reference added if missing), full 12.
(c) Taylor sequential kNN chain on ResNet8x2 features (B arm).
(d) batch aggregation at B32/B64 (E arm).
"""
from __future__ import annotations

import json
import os
import sys
import time

import numpy as np

from pc_tests import b1_literature as B
from pc_tests import b1_bank12 as K
from hpc.a40_cascades import BUDGET_PP, lock_choice

BB = "r8w2"
LAMS = [0.005, 0.01, 0.02, 0.03, 0.05, 0.08, 0.12, 0.2]
GAMMAS = (0.5, 1.0, 2.0)
TAUS = (0.0, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)
RULES = ("old", "b90", "b95")
SEEDS = (42, 43, 44)
WORK = K.WORK
OUT = K.OUT


def log(*a):
    B.log(*a)


# ------------------------------------------------------------------ pools

def ncost(D):
    """mean over the two objectives of the B1 cost normalised by R101."""
    return 0.5 * (D.pipe["latency"][:, 0] / D.pipe["latency"][K.REF, 0] + D.pipe["energy"][:, 0] / D.pipe["energy"][K.REF, 0])


def oracle_acc(Y, S):
    return float(Y[:, sorted(S)].max(1).mean())


def greedy_pool(D, Y, k, cost_aware):
    S = [K.REF]
    nc = ncost(D)
    while len(S) < k:
        base = Y[:, S].max(1)
        best = None
        for m in range(D.n):
            if m in S:
                continue
            g = float((Y[:, m] & ~base).mean())
            sc = g / nc[m] if cost_aware else g
            key = (sc, -nc[m])
            if best is None or key > best[0]:
                best = (key, m, g)
        S.append(best[1])
    return S


def taylor_pool(D, Y, theta=0.005):
    """Algorithm 1 (Taylor et al.): first = the model that is optimal (cheapest correct) for most images, then the model most
    accurate on the images the pool still gets wrong; stop when the pool-accuracy gain < theta. Reference appended if missing."""
    nc = ncost(D)
    n = len(Y)
    opt = np.full(n, -1)
    order = np.argsort(nc, kind="stable")
    for m in order[::-1]:
        opt[Y[:, m]] = m                      # cheapest correct overwrites last
    cnt = np.bincount(opt[opt >= 0], minlength=D.n)
    S, steps = [int(cnt.argmax())], []
    acc = float(Y[:, S[0]].mean())
    steps.append(dict(model=D.names[S[0]], oracle_acc=100 * acc, gain=100 * acc))
    while len(S) < D.n:
        base = Y[:, S].max(1)
        gains = [(float((Y[:, m] & ~base).mean()), -nc[m], m) for m in range(D.n) if m not in S]
        g, _, m = max(gains)
        if g < theta:
            break
        S.append(m)
        steps.append(dict(model=D.names[m], oracle_acc=100 * float(Y[:, S].max(1).mean()), gain=100 * g))
    added_ref = K.REF not in S
    if added_ref:
        S.append(K.REF)
    return S, steps, added_ref


def pools(D):
    Y = D.correct["dev"][:, D.dev].T
    P, info = {"full12": list(range(D.n))}, {}
    for k in (2, 3, 5):
        P[f"g{k}"] = greedy_pool(D, Y, k, False)
        P[f"c{k}"] = greedy_pool(D, Y, k, True)
    P["taylor"], steps, ar = taylor_pool(D, Y)
    info["taylor"] = dict(steps=steps, reference_added=ar)
    return P, info


def oracle_curve(D):
    Yd, Yc = D.correct["dev"][:, D.dev].T, D.correct["dev"][:, D.cal].T
    S, rows = [K.REF], []
    rows.append(dict(size=1, added=D.names[K.REF], dev=100 * oracle_acc(Yd, S), cal=100 * oracle_acc(Yc, S)))
    while len(S) < D.n:
        base = Yd[:, S].max(1)
        m = max((m for m in range(D.n) if m not in S), key=lambda m: (float((Yd[:, m] & ~base).mean()), -ncost(D)[m]))
        S.append(m)
        rows.append(dict(size=len(S), added=D.names[m], dev=100 * oracle_acc(Yd, S), cal=100 * oracle_acc(Yc, S)))
    return rows


# ------------------------------------------------------------------ policy training

def cost_norm(D, basis, o=None):
    if basis == "C":
        return D.pipe["energy"][:, 0] / D.pipe["energy"][K.REF, 0]
    ch = B.A40_SHARE * D.pipe[o][K.REF, 0]
    return (ch + D.pipe[o][:, 0]) / D.pipe[o][K.REF, 0]


def fit_pi(D, X, fit_idx, cn, reward, param, est, head, seed, mask):
    torch = B.torch_mod()
    import torch.nn.functional as F
    Cf = torch.as_tensor(D.correct["dev"].T[fit_idx].astype(np.float32))
    cnt = torch.as_tensor(cn.astype(np.float32))
    if reward == "R1":
        U = Cf - param * cnt[None]
    else:
        U = torch.where(Cf > 0.5, 1 - cnt[None] ** 2, torch.full_like(Cf, -param))
    mk = torch.as_tensor(mask)
    gen = torch.Generator(); gen.manual_seed(seed)

    def logits_of(net, xb):
        o_ = net(xb)
        lg = o_ if head == "plain" else net.loga.exp() * (o_.sigmoid() - param * cnt[None])
        return lg.masked_fill(~mk, -1e9)

    def loss_fn(net, x, idx, tr):
        lg = logits_of(net, x[idx])
        u = U[idx]
        pi = lg.softmax(1)
        if (not tr) or est == "exact":
            return -(pi * u).sum(1).mean()
        a = torch.multinomial(pi.detach(), 1, generator=gen)[:, 0]
        r = u.gather(1, a[:, None])[:, 0]
        base = (r.sum() - r) / max(len(r) - 1, 1)
        return -((r - base) * F.log_softmax(lg, 1).gather(1, a[:, None])[:, 0]).mean()

    net, info = B.train(X[fit_idx], loss_fn, seed, kind=head, epochs=200 if est == "exact" else 300, patience=20 if est == "exact" else 40)

    def pi_fn(Xn):
        with torch.no_grad():
            return logits_of(net, torch.as_tensor(Xn)).softmax(1).numpy().astype(np.float32)
    pi_fn.info = info
    return pi_fn


def oof_lams(D, X, cn, mask, seed, folds=3):
    dev = D.dev
    fid = np.random.default_rng(3000 + seed).permutation(len(dev)) % folds
    C = D.correct["dev"][:, dev]
    out = {}
    for lam in LAMS:
        lab = np.zeros(len(dev), int)
        for f in range(folds):
            pi = fit_pi(D, X, dev[fid != f], cn, "R1", lam, "exact", "plain", seed, mask)
            lab[fid == f] = pi(X[dev[fid == f]]).argmax(1)
        out[lam] = (float(100 * (C[lab, np.arange(len(dev))].mean() - C[K.REF].mean())), float((lab != K.REF).mean()))
    near = [l for l in LAMS if -1.75 <= out[l][0] <= 0.25 and out[l][1] > 0.005]
    if len(near) < 3:
        near = sorted(LAMS, key=lambda l: abs(out[l][0] + 0.9))[:3]
    return sorted(near), out


def st_fit_arms(D, seed):
    path = WORK / f"arms_{seed}.npz"
    if path.exists():
        return
    P, pinfo = pools(D)
    X = {s: B.feats(D, BB, s) for s in ("dev", "test")}
    res, meta = {}, dict(pools={k: [D.names[m] for m in v] for k, v in P.items()}, pool_info=pinfo, oof={}, grids={})

    def run(pool, basis, o, reward, params, est, head, tag):
        mask = np.zeros(D.n, bool); mask[P[pool]] = True
        cn = cost_norm(D, basis, o)
        for prm in params:
            pi = fit_pi(D, X["dev"], D.dev, cn, reward, prm, est, head, seed, mask)
            key = f"{pool}|{basis}|{tag}|{prm}"
            res[key + "|cal"] = pi(X["dev"][D.cal]).astype(np.float16)
            res[key + "|test"] = pi(X["test"]).astype(np.float16)
    t0 = time.time()
    # C arm: energy-normalised cost, full bank, trained once (locked for both objectives)
    mask = np.ones(D.n, bool)
    cnC = cost_norm(D, "C")
    near, oo = oof_lams(D, X["dev"], cnC, mask, seed)
    meta["oof"]["full12|C"] = {str(k): v for k, v in oo.items()}; meta["grids"]["full12|C"] = near
    run("full12", "C", None, "R1", near, "exact", "plain", "R1-exact-plain")
    run("full12", "C", None, "R2", GAMMAS, "exact", "plain", "R2-exact-plain")
    log("arms", seed, "C done", f"{time.time() - t0:.0f}s")
    for o in K.OBJ:
        for pool in P:
            mask = np.zeros(D.n, bool); mask[P[pool]] = True
            near, oo = oof_lams(D, X["dev"], cost_norm(D, "F", o), mask, seed)
            meta["oof"][f"{pool}|F|{o}"] = {str(k): v for k, v in oo.items()}; meta["grids"][f"{pool}|F|{o}"] = near
            run(pool, f"F-{o}", o, "R1", near, "exact", "plain", "R1-exact-plain")
            run(pool, f"F-{o}", o, "R2", GAMMAS, "exact", "plain", "R2-exact-plain")
            run(pool, f"F-{o}", o, "R1", near, "reinforce", "factor", "R1-reinforce-factor")
            log("arms", seed, o, pool, f"{time.time() - t0:.0f}s")
    np.savez_compressed(path, **res)
    B.jdump(WORK / f"arms_{seed}.json", meta)


# ------------------------------------------------------------------ Taylor kNN chain (arm B)

def knn_chain(D, o, pool_mode, X):
    """Chain over pool (order = Algorithm 1) with K=5 Euclidean kNN, min-max scaled features, majority >= 3 votes; fallback R101."""
    from sklearn.neighbors import NearestNeighbors
    dev = D.dev
    Y = D.correct["dev"][:, dev].T
    cost = D.pipe[o][:, 0]
    opt = np.full(len(dev), -1)
    for m in np.argsort(cost, kind="stable")[::-1]:
        opt[Y[:, m]] = m
    cnt = np.bincount(opt[opt >= 0], minlength=D.n)
    S = [int(cnt.argmax())]
    chain_gains = [100 * float(Y[:, S[0]].mean())]
    while len(S) < D.n:
        base = Y[:, S].max(1)
        g, _, m = max((float((Y[:, m] & ~base).mean()), -cost[m], m) for m in range(D.n) if m not in S)
        if pool_mode == "taylor" and g < 0.005:
            break
        S.append(m); chain_gains.append(100 * g)
    lo, hi = X["dev"][dev].min(0), X["dev"][dev].max(0)
    sc = lambda A: np.clip((A - lo) / np.maximum(hi - lo, 1e-9), 0, 1)
    nn = NearestNeighbors(n_neighbors=5).fit(sc(X["dev"][dev]))
    out = {}
    for split, rows in (("cal", D.cal), ("test", None)):
        A = sc(X["dev"][rows] if rows is not None else X["test"])
        idx = nn.kneighbors(A, return_distance=False)
        lab = np.full(len(A), K.REF)
        done = np.zeros(len(A), bool)
        for m in S:
            yes = ((opt[idx] == m).sum(1) >= 3) & ~done
            lab[yes] = m; done |= yes
        out[split] = lab
    # measured per-image kNN query time on this PC (CPU, one thread, brute force over the fit set)
    q = sc(X["dev"][D.cal][:50])
    t0 = time.perf_counter()
    for i in range(50):
        nn.kneighbors(q[i:i + 1], return_distance=False)
    knn_ms = 1000 * (time.perf_counter() - t0) / 50
    return dict(chain=[D.names[m] for m in S], gains=chain_gains, lab=out, knn_ms_pc=knn_ms)


# ------------------------------------------------------------------ lock helpers

def stats_cal(D, lab, o, boot):
    C = D.correct["dev"]
    idx = D.cal
    ref = C[K.REF, idx].astype(float)
    st = B.candidate_stats(D, "dev", idx, lab, o, BB)
    d = 100 * (C[lab, idx].astype(float) - ref)
    st.update(lab=lab, lo90=boot.lower(d, 90), lo95=boot.lower(d, 95))
    return st


def fixed_cands(D, o, boot):
    C = D.correct["dev"]
    idx = D.cal
    ref = C[K.REF, idx].astype(float)
    out = []
    for j in range(D.n):
        d = 100 * (C[j, idx].astype(float) - ref)
        out.append(dict(policy=dict(family="fixed", model=j, name=f"fixed {D.names[j]}"), acc=100 * float(C[j, idx].mean()),
                        cost={o: D.fixed(j, 1, o)}, lo90=boot.lower(d, 90), lo95=boot.lower(d, 95)))
    return out


def pick(cands, rule, ref_acc, o):
    if rule == "old":
        ok = [c for c in cands if c["acc"] >= ref_acc - BUDGET_PP - 1e-9]
    else:
        key = "lo90" if rule == "b90" else "lo95"
        ok = [c for c in cands if c[key] >= -BUDGET_PP - 1e-9]
    return min(ok, key=lambda c: (c["cost"][o], -c["acc"])) if ok else None


def labs_from_pi(pi, tau):
    pi = pi.astype(np.float32)
    lab = pi.argmax(1)
    lab = np.where(pi.max(1) >= tau - 1e-9, lab, K.REF)
    return lab


def st_calibrate_arms(D):
    boot = B.Boot(len(D.cal), 3)
    ref_acc = 100 * float(D.correct["dev"][K.REF, D.cal].mean())
    lock, files = {}, {}
    Y = D.correct["dev"]
    metas = {s: json.loads((WORK / f"arms_{s}.json").read_text()) for s in SEEDS}
    for seed in SEEDS:
        p = WORK / f"arms_{seed}.npz"
        files[str(p)] = B.sha(p)
        Z = np.load(p)
        keys = sorted({k.rsplit("|", 1)[0] for k in Z.files})
        for key in keys:
            pool, basis, tag, prm = key.split("|")
            objs = K.OBJ if basis == "C" else [basis.split("-")[1]]
            for o in objs:
                cands = []
                pic = Z[key + "|cal"]
                for tau in TAUS:
                    lab = labs_from_pi(pic, tau)
                    if (lab == K.REF).all():
                        continue
                    st = stats_cal(D, lab, o, boot)
                    st["policy"] = dict(family="pi", key=key, tau=tau, name=f"{prm} tau={tau}")
                    cands.append(st)
                lock[f"{seed}|{pool}|{basis}|{tag}|{prm}|{o}"] = dict(o=o, seed=seed, pool=pool, basis=basis, tag=tag, param=prm, cands=cands)
        log("arms calibrate: candidates", seed)
    # group params into arms: arm = (seed, pool, basis, tag, objective); lock over all (param, tau) candidates
    arms = {}
    for k, v in lock.items():
        arms.setdefault((v["seed"], v["pool"], v["basis"], v["tag"], v["o"]), []).extend(v["cands"])
    final = {}
    for (seed, pool, basis, tag, o), cands in arms.items():
        fx = fixed_cands(D, o, boot)
        for rule in RULES:
            ch, fo = pick(cands + fx, rule, ref_acc, o), pick(cands, rule, ref_acc, o)
            final[f"{seed}|{pool}|{basis}|{tag}|{rule}|{o}"] = B.pack_lock(
                D, ch, fo, ref_acc, o, BB, boot, seed, BB, f"{pool}|{basis}|{tag}", rule, False)
    # arm B: kNN chain
    X = {s: B.feats(D, BB, s) for s in ("dev", "test")}
    kn_labs = {}
    for o in K.OBJ:
        fx = fixed_cands(D, o, boot)
        for pm in ("taylor", "full12"):
            r = knn_chain(D, o, pm, X)
            kn_labs[f"{pm}|{o}|cal"], kn_labs[f"{pm}|{o}|test"] = r["lab"]["cal"], r["lab"]["test"]
            st = stats_cal(D, r["lab"]["cal"], o, boot)
            st["policy"] = dict(family="knn", pool=pm, name=f"kNN chain ({pm})")
            for rule in RULES:
                ch, fo = pick([st] + fx, rule, ref_acc, o), (st if pick([st], rule, ref_acc, o) else None)
                v = B.pack_lock(D, ch, fo, ref_acc, o, BB, boot, 42, BB, f"knn-{pm}", rule, False)
                v["knn_chain"] = dict(chain=r["chain"], gains=r["gains"], knn_ms_pc=r["knn_ms_pc"])
                final[f"42|{pm}|knn|knn-chain|{rule}|{o}"] = v
    np.savez_compressed(WORK / "knn_labels.npz", **kn_labs)
    files[str(WORK / "knn_labels.npz")] = B.sha(WORK / "knn_labels.npz")
    B.jdump(OUT / "lock_arms.json", dict(phase="calibration", test_evaluated=False, files=files, budget_pp=BUDGET_PP, ref_acc=ref_acc,
                                         locked=final, pools=metas[42]["pools"], pool_info=metas[42]["pool_info"],
                                         oracle_curve=oracle_curve(D)))
    log("arms locks", len(final))


def st_test_arms(D):
    lock = json.loads((OUT / "lock_arms.json").read_text())
    for p, h in lock["files"].items():
        if B.sha(p) != h:
            sys.exit(f"locked file changed: {p}")
    boot = B.Boot(len(D.labels["test"]), 4)
    idx = np.arange(len(D.labels["test"]))
    Zs, kn, rows = {}, np.load(WORK / "knn_labels.npz"), []
    for key, L in lock["locked"].items():
        o, seed = L["objective"], L["seed"]
        arms = [("locked", L["chosen"])]
        if L["fallback"] and L["forced"]:
            arms.append(("forced", L["forced"]))
        for tag, c in arms:
            if c is None:
                continue
            pol = c["policy"]
            if pol["family"] == "fixed":
                lab = np.full(len(idx), pol["model"])
            elif pol["family"] == "knn":
                lab = kn[f"{pol['pool']}|{o}|test"]
            else:
                Z = Zs.setdefault(seed, np.load(WORK / f"arms_{seed}.npz"))
                lab = labs_from_pi(Z[pol["key"] + "|test"], pol["tau"])
            r = B.stats_on(D, "test", idx, lab, o, BB, boot, D.conf_ref["test"])
            r.update(key=key, arm=tag, seed=seed, backbone=BB, kind=L["kind"], rule=L["rule"], shrink=False, objective=o, policy=pol["name"],
                     policy_family=pol["family"], fallback=L["fallback"], cal_gap_pp=c["cal_gap_pp"], cal=c.get("cal"))
            rows.append(r)
    B.jdump(OUT / "test_rows_arms.json", rows)
    log("arms test rows", len(rows))


def main():
    sts = [s for s in sys.argv[1:] if not s.startswith("--")]
    D = K.patch(K.Data12(selftest="--selftest" in sys.argv))
    for st in sts or ["fit", "calibrate", "test"]:
        if st == "fit":
            for seed in [int(v) for v in os.environ.get("B1_SEEDS", "42,43,44").split(",")]:
                st_fit_arms(D, seed)
        elif st == "calibrate":
            st_calibrate_arms(D)
        elif st == "test":
            if D.correct["test"] is None:
                sys.exit("bank12 official test predictions not available yet")
            st_test_arms(D)
        log("done", st)


if __name__ == "__main__":
    main()
