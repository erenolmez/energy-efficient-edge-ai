"""Arm E: complementarity-pool expected-reward policy (Taylor pool, R1 exact, hardware-aware F cost) with batch aggregation at B32 / B64.

Per-image policy pi (b1_bank12_arms, pool 'taylor', basis F-<objective>, tag R1-exact-plain, all lambda x tau candidates).
Two ways to serve a request of b images:
  batch    mean_i pi_i -> ONE model for the whole request (argmax of the mean; reference if max < tau)
  sub      per-image decisions, images grouped into per-model sub-batches
Cost per request (A40 trt_fp16 pipeline table, B in {1,8,16,32,64,128}): router charge = 14% of the fixed-R101 request cost at that b
(ASSUMED to scale like R101; the measured 14% is for B1) + model cost at b (batch) or sum_m cost_m(n_m) with cost_m(n) interpolated
linearly between the probed batch sizes, 0 for n_m = 0 (sub; interpolation is an assumption). Fixed models (cost at b) compete.
Lock on router_calibration 2k (30 random request draws, as routers_v2) under old / b90 / b95 (bootstrap over requests); test 10k only
after the lock file exists (needs the bank12 official predictions). Deep Sets / learned set aggregation: HPC jobs, not run here.
"""
from __future__ import annotations

import json
import sys

import numpy as np

from pc_tests import b1_literature as B
from pc_tests import b1_bank12 as K
from pc_tests import b1_bank12_arms as A
from hpc.a40_serving import make_stream
from hpc.a40_cascades import BUDGET_PP

BATCH = (32, 64)
POOL = "taylor"
TAG = "R1-exact-plain"


def req_cost(D, o, b, mode, lab, bt):
    """lab: nb x b model per image (batch mode: constant along axis 1)."""
    bi = K.BATCHES.index(b)
    charge = B.A40_SHARE * D.pipe[o][K.REF, bi]
    if mode == "batch":
        return charge + D.pipe[o][lab[:, 0], bi]
    tot = np.full(len(lab), charge)
    for m in range(D.n):
        n = (lab == m).sum(1)
        c = np.interp(n, [0] + list(K.BATCHES), [0.0] + list(D.pipe[o][m]))
        tot += np.where(n > 0, c, 0.0)
    return tot


def decide(pi, bt, mode, tau):
    p = pi[bt].astype(np.float32)                         # nb x b x N
    if mode == "batch":
        mp = p.mean(1)
        m = np.where(mp.max(1) >= tau - 1e-9, mp.argmax(1), K.REF)
        return np.repeat(m[:, None], bt.shape[1], 1)
    lab = p.argmax(2)
    return np.where(p.max(2) >= tau - 1e-9, lab, K.REF)


def evaluate(D, split, lab, bt, o, b, mode, idx_to_row):
    C = D.correct[split]
    cb = C[:, bt]                                          # N x nb x b
    got = np.take_along_axis(cb, lab[None], 0)[0].mean(1)  # per-request accuracy
    ref = cb[K.REF].mean(1)
    cost = req_cost(D, o, b, mode, lab, bt)
    fixed = D.pipe[o][K.REF, K.BATCHES.index(b)]
    if mode == "batch":
        share = np.bincount(lab[:, 0], minlength=D.n) / len(lab)
        rnd = share @ cb.mean(2)                           # request-level shuffle of the same decisions
    else:
        cnt = np.stack([(lab == m).sum(1) for m in range(D.n)], 1) / lab.shape[1]
        rnd = np.einsum("km,mkb->kb", cnt, cb).mean(1)
    return dict(acc=100 * got.mean(), gap=100 * (got - ref).mean(), diff=100 * (got - ref), rnd_gap=100 * (rnd - ref).mean(),
                lift=100 * (got - rnd).mean(), lift_v=100 * (got - rnd), saving=100 * (1 - cost.mean() / fixed),
                leave=100 * float((lab != K.REF).mean()), shares={D.short[m]: round(100 * float((lab == m).mean()), 1) for m in range(D.n) if (lab == m).any()})


def main():
    sts = [s for s in sys.argv[1:] if not s.startswith("--")]
    D = K.patch(K.Data12(selftest="--selftest" in sys.argv))
    out = K.OUT / "lock_batch.json"
    rng = np.random.default_rng(5)
    if "calibrate" in sts:
        rows, files = [], {}
        for seed in A.SEEDS:
            p = K.WORK / f"arms_{seed}.npz"
            files[str(p)] = B.sha(p)
            Z = np.load(p)
            for o in K.OBJ:
                keys = sorted({k.rsplit("|", 1)[0] for k in Z.files if k.startswith(f"{POOL}|F-{o}|{TAG}|")})
                for b in BATCH:
                    crng = np.random.default_rng([11, b])
                    bt = np.concatenate([D.cal[make_stream(len(D.cal), b, crng)[0]] for _ in range(30)])
                    boot = B.Boot(len(bt), 6)
                    cands = []
                    for mode in ("batch", "sub"):
                        for key in keys:
                            pi_full = np.zeros((10000, D.n), np.float32)
                            pi_full[D.cal] = Z[key + "|cal"].astype(np.float32)
                            for tau in A.TAUS:
                                lab = decide(pi_full, bt, mode, tau)
                                r = evaluate(D, "dev", lab, bt, o, b, mode, None)
                                cands.append(dict(mode=mode, key=key, tau=tau, r=r,
                                                  lo90=boot.lower(r["diff"], 90), lo95=boot.lower(r["diff"], 95)))
                    ref_acc = 100 * D.correct["dev"][K.REF, bt].mean()
                    fx = []
                    for j in range(D.n):
                        d = 100 * (D.correct["dev"][j, bt].mean(1) - D.correct["dev"][K.REF, bt].mean(1))
                        fx.append(dict(model=j, acc=100 * D.correct["dev"][j, bt].mean(), cost=D.pipe[o][j, K.BATCHES.index(b)],
                                       lo90=boot.lower(d, 90), lo95=boot.lower(d, 95)))
                    for rule in A.RULES:
                        def ok(acc, lo90, lo95):
                            return acc >= ref_acc - BUDGET_PP - 1e-9 if rule == "old" else (lo90 if rule == "b90" else lo95) >= -BUDGET_PP - 1e-9
                        pool_ok = [c for c in cands if ok(c["r"]["acc"], c["lo90"], c["lo95"]) and c["r"]["leave"] > 0]
                        fx_ok = [f for f in fx if ok(f["acc"], f["lo90"], f["lo95"])]
                        for mode in ("batch", "sub"):
                            pm = [c for c in pool_ok if c["mode"] == mode]
                            best = min(pm, key=lambda c: (-c["r"]["saving"], -c["r"]["acc"])) if pm else None
                            fbest = min(fx_ok, key=lambda f: f["cost"]) if fx_ok else None
                            fixed_saving = 100 * (1 - fbest["cost"] / D.pipe[o][K.REF, K.BATCHES.index(b)]) if fbest else -1e9
                            routed = best is not None and best["r"]["saving"] > fixed_saving + 1e-12
                            rows.append(dict(seed=seed, objective=o, batch=b, mode=mode, rule=rule, fallback=not routed,
                                             chosen=dict(key=best["key"], tau=best["tau"]) if routed else None,
                                             forced=dict(key=best["key"], tau=best["tau"]) if best else None,
                                             cal={k: v for k, v in (best["r"] if best else {}).items() if k not in ("diff", "lift_v")},
                                             best_fixed=D.short[fbest["model"]] if fbest else None, best_fixed_saving=fixed_saving))
        B.jdump(out, dict(phase="calibration", test_evaluated=False, files=files, rows=rows))
        B.log("batch locks", len(rows))
    if "test" in sts:
        if D.correct["test"] is None:
            sys.exit("bank12 official test predictions not available yet")
        lock = json.loads(out.read_text())
        for p, h in lock["files"].items():
            if B.sha(p) != h:
                sys.exit(f"locked file changed: {p}")
        res = []
        n = len(D.labels["test"])
        for r in lock["rows"]:
            arm = r["chosen"] or r["forced"]
            if arm is None:
                res.append(dict(r, test=None)); continue
            Z = np.load(K.WORK / f"arms_{r['seed']}.npz")
            bt = make_stream(n, r["batch"], np.random.default_rng([1, r["batch"]]), None)[0]
            pi = Z[arm["key"] + "|test"].astype(np.float32)
            lab = decide(pi, bt, r["mode"], arm["tau"])
            ev = evaluate(D, "test", lab, bt, r["objective"], r["batch"], r["mode"], None)
            boot = B.Boot(len(bt), 7)
            ev["gap_ci"] = boot.ci(ev["diff"]); ev["lift_ci"] = boot.ci(ev["lift_v"])
            for k in ("diff", "lift_v"):
                ev.pop(k)
            res.append(dict(r, test=ev, test_arm="locked" if r["chosen"] else "forced"))
        B.jdump(K.OUT / "test_rows_batch.json", res)
        B.log("batch test rows", len(res))


if __name__ == "__main__":
    main()
