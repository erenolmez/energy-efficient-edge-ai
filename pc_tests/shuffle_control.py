"""Difficulty-matched shuffle control for the locked strengths-router policies (offline, no GPU).

For each locked routed arm (and each forced arm of a fallback family) on a stream: the per-image model choices are
replayed from the saved router scores. Control: within each ResNet101-confidence decile of the stream's images, the
same multiset of model choices is shuffled over the images (exact expectation: each image gets that decile's model
shares). If the router only learned "send easy images to cheap models", the control keeps the accuracy; the
difference routed - control is what the router adds beyond difficulty. Calibration = the 30 lock draws (B1: one),
test = the timed test stream. Accuracy only.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np

from pc_tests import pc_full_pipeline as P
from pc_tests import strengths_router as S
from hpc.a40_serving import make_stream
from hpc.a40_cascades import boot_ci

REF, MNL = P.REF, P.MNL


def control(lab, bt, correct, conf_ref, bins=10):
    """lab, bt: nb x B. Returns per-request routed and control accuracy sums (for the bootstrap)."""
    ix, lb = bt.ravel(), lab.ravel()
    got = correct[lb, ix].astype(float)
    q = np.quantile(conf_ref[ix], np.linspace(0, 1, bins + 1)[1:-1])
    d = np.digitize(conf_ref[ix], q)
    exp = np.zeros(len(ix))
    for k in range(bins):
        m = d == k
        if not m.any():
            continue
        share = np.bincount(lb[m], minlength=correct.shape[0]) / m.sum()
        exp[m] = share @ correct[:, ix[m]]
    return got.reshape(bt.shape), exp.reshape(bt.shape)


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--runs", nargs="+", default=["strengths_v1", "strengths_tiny_pre40k", "strengths_tiny_e2e8k"])
    a0 = p.parse_args(argv)
    base = P.REPO / "artifacts"
    a = argparse.Namespace(output=base / "strengths_v1", split=P.MAIN / "artifacts" / "router6_hpc128_v1" / "development" / "split.json",
                           cifar=P.MAIN.parent / "brand_new_pearl" / "data", seed=0, draws=30)
    R = P.Run(a)
    lab_dev, role = R.data("dev")[1], R.data("dev")[2]
    lab_test = R.data("test")[1]
    out, md = {}, ["# Difficulty-matched shuffle control (offline, accuracy only)", "",
                   "Control = the same model choices shuffled among images in the same ResNet101-confidence decile. "
                   "'added' = routed - control (pp) with a 95% bootstrap CI over requests. Forced arms are fallback "
                   "cases shown anyway.", ""]
    brng = np.random.default_rng(7)
    for run in a0.runs:
        d = base / run
        lock = json.loads((d / "calibration" / "lock.json").read_text())
        md += [f"## {run}", "", "| split | B | arm | locks | routed acc | control acc | added [CI] | R101 share |",
               "|---|---|---|---|---|---|---|---|"]
        res = []
        for split in ("calibration", "test"):
            npz = np.load(d / "pass" / f"{'dev' if split == 'calibration' else 'test'}.npz")
            sc = np.load(d / "pass" / f"{'dev' if split == 'calibration' else 'test'}_scores.npz")
            labels = lab_dev if split == "calibration" else lab_test
            n = len(labels)
            preds = {j: npz["preds"][j] for j in range(8)}
            confs = {j: npz["confs"][j].astype(float) for j in range(8)}
            Sd = {k: sc[k].astype(float) for k in sc.files}
            for k in Sd:
                preds[k], confs[k] = np.zeros(n, int), np.ones(n)
            correct = np.concatenate([npz["preds"] == labels[None], np.zeros((1, n), bool)], 0)
            for b in P.BATCHES:
                if split == "calibration":
                    ci = np.flatnonzero(role == 1)
                    crng = np.random.default_rng([11, b])
                    bts = [ci[make_stream(len(ci), b, crng)[0]] for _ in range(1 if b == 1 else 30)]
                else:
                    bts = [make_stream(n, b, np.random.default_rng([1, b]), None)[0]]
                bt = np.concatenate(bts)
                seen = {}
                for key, L in lock["locked"].items():
                    if L["batch"] != b:
                        continue
                    pol, tag = (L["forced"]["policy"], "forced") if L["fallback"] else (L["policy"], "")
                    nm = f"{L['family']}{' (forced)' if tag else ''}: {pol['name']}"
                    seen.setdefault(nm, [pol, []])[1].append(L["objective"][0] + (" forced" if tag else ""))
                for nm, (pol, keys) in seen.items():
                    _, lab = S.simulate2(pol, bt, preds, confs, Sd, REF, MNL)
                    if (lab == REF).all():
                        continue                        # all ResNet101: nothing to shuffle
                    got, exp = control(lab, bt, correct, confs[REF])
                    diff = got - exp
                    row = dict(split=split, batch=b, arm=nm, locks=keys, routed=100 * got.mean(), control=100 * exp.mean(),
                               added_pp=100 * diff.mean(), added_ci=[100 * v for v in boot_ci(diff, brng, 500)],
                               r101_share=float((lab == REF).mean()))
                    res.append(row)
                    md.append(f"| {split} | {b} | {nm} | {', '.join(keys)} | {row['routed']:.2f}% | {row['control']:.2f}% | "
                              f"{row['added_pp']:+.2f} [{row['added_ci'][0]:+.2f}, {row['added_ci'][1]:+.2f}] | "
                              f"{100 * row['r101_share']:.0f}% |")
        out[run] = res
        md.append("")
    P.write(base / "shuffle_control.json", out)
    (base / "shuffle_control.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    sys.exit(main())
