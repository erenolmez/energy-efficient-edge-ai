"""ImageNet confidence cascades on the saved per-image outputs (CPU only, no new inference).

Uses <collect>/val (calibration + held-out roles from split.json) and <collect>/v2, and the measured A40
costs (one or more costs JSON files from imagenet_collect.py costs; sub-batch costs are interpolated
linearly in batch size between measured points).

  two-stage   cheap model m runs on the whole batch; its least-confident images (max softmax below a
              threshold) go to ResNet101 as one sub-batch; everyone else keeps m's answer.
              Fixed escalation shares 10/25/50/75% (threshold = that quantile of m's calibration
              confidence) plus a threshold locked on calibration as the cheapest one within 1 pp of the
              best fixed classifier.
  chain       all 8 models in cost order; at every stage the images whose confidence is >= tau exit.
  jump        the same chain over the Pareto models only (each more accurate on calibration than every
              cheaper one), so dominated models are jumped over.

Controls: fixed ResNet101, and random escalation: at every stage the per-batch exit counts are permuted
across batches and the exiting images are drawn at random (same total cost for two-stage). Accuracy per image does not depend on batching; cost does (sub-batch sizes).
Development results: thresholds use calibration only; held-out and V2 are evaluated once.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from imagenet_collect import MODELS, REFERENCE, write_json, log  # noqa: E402

BATCHES = (1, 8, 16, 32, 64, 128)
SHARES = (0.10, 0.25, 0.50, 0.75)
BUDGET_PP = 1.0
SHUFFLES = 10
SET_SEED = {"calibration": 1, "heldout": 2, "v2": 3}
REF = MODELS.index(REFERENCE)


def load_costs(paths):
    cost = {"latency": {}, "energy": {}}
    for p in paths:
        if not Path(p).exists():
            log(costs_missing=str(p))
            continue
        s = json.loads(Path(p).read_text())["summary"]
        for n, d in s.items():
            for b, v in d.items():
                cost["latency"].setdefault(n, {})[int(b)] = v["latency_ms"]
                cost["energy"].setdefault(n, {})[int(b)] = v["energy_j"]
    return cost


class Cost:
    def __init__(self, table):
        self.t = {n: (np.array(sorted(d)), np.array([d[b] for b in sorted(d)])) for n, d in table.items()}

    def __call__(self, m, k):
        """Cost of one forward pass of model index m on a sub-batch of k images (0 -> 0)."""
        b, c = self.t[MODELS[m]]
        k = np.asarray(k, float)
        return np.where(k > 0, np.interp(k, b, c), 0.0)   # below the smallest measured size: that size's cost


def batches(n, B, s, seed):
    nb = n // B
    return np.random.default_rng([seed, B, s]).permutation(n)[:nb * B].reshape(nb, B)


def run_chain(order, taus, conf, correct, B, cost, seed, rng=None):
    """order: model indices; taus: exit threshold per stage (the last stage takes everyone left).
    Returns accuracy %, mean cost per batch, share of images reaching each stage. With rng, the same
    number of images exits at every stage of every batch, but chosen at random (same cost)."""
    n = conf.shape[1]
    hit, tot, csum, nbat, reached = 0, 0, 0.0, 0, np.zeros(len(order))
    for s in range(SHUFFLES):
        idx = batches(n, B, s, seed)
        alive = np.ones(idx.shape, bool)
        for j, m in enumerate(order):
            na = alive.sum(1)
            csum += float(cost(m, na).sum())
            reached[j] += na.sum()
            cor = correct[m][idx]
            if j == len(order) - 1:
                hit += int((cor & alive).sum())
                break
            stay = alive & (conf[m][idx] >= taus[j])
            if rng is not None:
                # same multiset of per-batch exit counts (counts permuted across batches, so B=1 is not
                # trivially identical), exiting images chosen at random among those still alive
                k = np.minimum(rng.permutation(stay.sum(1)), na)
                key = np.where(alive, rng.random(idx.shape), 2.0)
                rank = np.argsort(np.argsort(key, 1), 1)
                stay = alive & (rank < k[:, None])
            hit += int((cor & stay).sum())
            alive &= ~stay
        tot += idx.size
        nbat += idx.shape[0]
    return 100 * hit / tot, csum / nbat, (reached / tot).round(4).tolist()


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--collect", required=True)
    p.add_argument("--split", required=True)
    p.add_argument("--costs", nargs="+", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--perms", type=int, default=50)
    a = p.parse_args(argv)
    out = Path(a.output)
    out.mkdir(parents=True, exist_ok=True)
    sp = json.loads(Path(a.split).read_text())
    z = np.load(Path(a.collect) / "val" / "labels.npz")
    sets = {"calibration": (z["conf"][:, sp["calibration"]].astype(float), z["correct"][:, sp["calibration"]]),
            "heldout": (z["conf"][:, sp["heldout"]].astype(float), z["correct"][:, sp["heldout"]])}
    v2 = Path(a.collect) / "v2" / "labels.npz"
    if v2.exists():
        y = np.load(v2)
        sets["v2"] = (y["conf"].astype(float), y["correct"])
    costs = load_costs(a.costs)
    have = sorted(set.intersection(*[set(d) for d in costs["latency"].values() if d]))
    Bs = [b for b in BATCHES if b >= min(have)]
    log(measured_batches=have, evaluated_batches=Bs)
    cal_conf, cal_cor = sets["calibration"]
    cal_acc = 100 * cal_cor.mean(1)
    budget = cal_acc.max() - BUDGET_PP
    rows = []

    def record(**r):
        rows.append(r)
        log(**r)

    for objective in ("latency", "energy"):
        cost = Cost(costs[objective])
        by_cost = sorted(range(8), key=lambda m: costs[objective][MODELS[m]][64])
        pareto, best = [], -1
        for m in by_cost:
            if cal_acc[m] > best:
                pareto.append(m)
                best = cal_acc[m]
        configs = [("two-stage", (m, REF)) for m in range(8) if m != REF] + \
                  [("chain", tuple(by_cost)), ("jump", tuple(pareto))]
        for kind, order in configs:
            name = kind + ":" + ">".join(MODELS[m] for m in order)
            params = []
            if kind == "two-stage":
                for sh in SHARES:
                    params.append((f"share{int(sh * 100)}", [float(np.quantile(cal_conf[order[0]], sh))]))
                grid = np.unique(np.quantile(cal_conf[order[0]], np.linspace(0, 1, 41)))
            else:
                grid = np.linspace(0.3, 0.99, 24)
            for B in Bs:
                # lock on calibration: cheapest threshold whose calibration accuracy meets the budget
                cands = []
                for t in grid:
                    taus = [t] * (len(order) - 1)
                    acc, c, _ = run_chain(order, taus, cal_conf, cal_cor, B, cost, SET_SEED["calibration"])
                    if acc >= budget:
                        cands.append((c, float(t)))
                ref_cal = float(cost(REF, B))
                plist = list(params)
                if cands and min(cands)[0] < ref_cal:
                    plist.append(("locked", [min(cands)[1]] * (len(order) - 1)))
                else:
                    record(objective=objective, config=name, batch=B, param="locked", set="calibration",
                           status="fallback to fixed resnet101 (no threshold within budget is cheaper)")
                for label, taus in plist:
                    for sname, (cf, cr) in sets.items():
                        if sname == "calibration" and label != "locked":
                            continue
                        acc, c, reach = run_chain(order, taus, cf, cr, B, cost, SET_SEED[sname])
                        ref_acc, ref_c = 100 * cr[REF].mean(), float(cost(REF, B))
                        rnd = [run_chain(order, taus, cf, cr, B, cost, SET_SEED[sname],
                                         rng=np.random.default_rng([B, i]))[0] for i in range(a.perms)]
                        record(objective=objective, config=name, batch=B, param=label, set=sname,
                               threshold=taus[0], acc=acc, gap_vs_r101_pp=acc - ref_acc,
                               saving_pct=100 * (1 - c / ref_c), stage_reach=reach,
                               random_acc=float(np.mean(rnd)), cascade_minus_random_pp=acc - float(np.mean(rnd)),
                               random_p=float(np.mean(np.array(rnd) >= acc)), status="routed")
    write_json(out / "cascade.json", rows)
    L = ["# ImageNet confidence cascades (saved outputs, A40 costs)", "",
         f"Budget: calibration accuracy >= {budget:.2f}% (best fixed {MODELS[int(cal_acc.argmax())]} "
         f"{cal_acc.max():.2f}% - 1 pp). Random = same per-batch counts escalated at random (same cost).",
         "Reach = share of images that run each stage.", ""]
    for objective in ("latency", "energy"):
        L += [f"## Objective: {objective}", "",
              "| config | B | param | set | gap vs R101 pp | saving % | cascade - random pp | p | reach |",
              "|---|---|---|---|---|---|---|---|---|"]
        for r in rows:
            if r["objective"] != objective:
                continue
            if r["status"] != "routed":
                L.append(f"| {r['config']} | {r['batch']} | locked | {r['set']} | fallback | - | - | - | - |")
                continue
            L.append(f"| {r['config']} | {r['batch']} | {r['param']} | {r['set']} | {r['gap_vs_r101_pp']:+.2f} | "
                     f"{r['saving_pct']:.1f} | {r['cascade_minus_random_pp']:+.2f} | {r['random_p']:.3f} | "
                     f"{'/'.join(f'{x:.2f}' for x in r['stage_reach'])} |")
        L.append("")
    (out / "cascade.md").write_text("\n".join(L), encoding="utf-8")
    log(done=str(out / "cascade.md"))


if __name__ == "__main__":
    main()
