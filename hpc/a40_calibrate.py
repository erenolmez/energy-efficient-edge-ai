"""Job 3: per-class calibration of the routers from classifier-validation statistics (calibration only).

Numpy re-analysis of numbers already measured on the A40 (deployed TensorRT predictions and
pipeline costs from stage A, router scores and A40 router costs from the cross-fit). Test set never
read. True labels are used only here, to calibrate and to judge, never as a router input.

Router scores per classifier (input-only routers; the batch-set router is batch-level and skipped):
  raw   the router's out-of-fold P(classifier j is right on the image)
  iso   per-classifier isotonic calibration of raw, fit out-of-fold (fit on 4 folds, apply to the 5th)

Policies (--policies), on the batch-mean score of each classifier:
  lambda    argmax_j mean score_j - lam * cost_j / cost_ResNet101 (161 lam values)
  cheapest  the cheapest classifier whose mean score is >= threshold t (0 to 1 in steps of 0.005),
            ResNet101 when none is; i.e. "if it predicts a model will be right, take the cheapest"

Per-class rule (the calibration rule). For a setting (lam or t), every calibration image of true class c
that is routed to classifier m gets the expected accuracy val_acc[m, c], the accuracy of m on
class c in classifier-validation (8 x 100 table, 50 val images per class). Per class,
  drop_c = val_acc[ResNet101, c] - sum_m share_cm * val_acc[m, c]
where share_cm is the fraction of class-c calibration images routed to m (over all repeats).
50 images per class means about +-5-10 pp noise, so the tolerance comes from that noise:
  sig:z:k   class c counts as worse when drop_c > z * SE_c, with SE_c the paired standard error of
            drop_c over the 50 val images of c; the setting passes when at most k classes are worse
            (z = 1.645, k = 5 is what chance alone gives with 100 classes)
  drop:X:k  class c counts as worse when drop_c > X pp; passes when at most k classes are worse
Among passing settings the one with the most (saves + rescues) per unit of cost is selected.

Judging, per image vs fixed ResNet101 on the same image (real calibration outcomes):
  save    the chosen model is cheaper than ResNet101 and right where ResNet101 is right
  rescue  the chosen model is right where ResNet101 is wrong
  loss    the chosen model is wrong where ResNet101 is right
  accuracy gap = (rescues - losses) / images
The same per-class rule is re-checked on the real pool outcomes (50 pool images per class), and
the val-predicted and real per-class drops are correlated. The overall 1 pp budget (mean gap
>= -1 pp and in >= 80% of repeats) is reported as a headline check only. Classifier-validation
picked the checkpoints, so val_acc is optimistic (ResNet101 about +1.5 pp vs the pool).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np

from hpc.a40_policy import (BATCHES, LAMBDAS, OBJECTIVES, REFERENCE, SetScorer, batchings_for, load_folds,
                            load_scores, load_stage_a, require)
from hpc.a40_crossfit import auroc


def isotonic_fit(x, y):
    """Pool-adjacent-violators on (x, y): returns (thresholds, values) of a non-decreasing step map."""
    order = np.argsort(x, kind="mergesort")
    xs, ys = np.asarray(x, float)[order], np.asarray(y, float)[order]
    vals, wts, right = [], [], []
    for xv, yv in zip(xs, ys):
        vals.append(yv)
        wts.append(1.0)
        right.append(xv)
        while len(vals) > 1 and vals[-2] > vals[-1]:
            w = wts[-2] + wts[-1]
            v = (vals[-2] * wts[-2] + vals[-1] * wts[-1]) / w
            r = right[-1]
            vals[-2:], wts[-2:], right[-2:] = [v], [w], [r]
    return np.asarray(right), np.asarray(vals)


def isotonic_apply(model, x):
    right, vals = model
    idx = np.searchsorted(right, np.asarray(x, float), side="left")
    return vals[np.clip(idx, 0, len(vals) - 1)]


def out_of_fold(score, correct, fold, fit, apply):
    """models x n calibrated scores: per classifier, fit on the other folds, apply to each fold."""
    out = np.empty_like(score, dtype=float)
    for j in range(score.shape[0]):
        for f in np.unique(fold):
            tr, te = fold != f, fold == f
            out[j][te] = apply(fit(score[j][tr], correct[j][tr]), score[j][te])
    return out


def calibrate_iso(prob, correct, fold):
    return out_of_fold(prob, correct, fold, isotonic_fit, isotonic_apply).clip(0, 1)


def parse_rule(text):
    kind, a, k = text.split(":")
    require(kind in ("sig", "drop"), f"Unknown class rule {text} (use sig:z:k or drop:pp:k)")
    return dict(text=text, kind=kind, value=float(a), max_worse=int(k))


def class_drop(ref_right, mix_right, labels, n_classes=100):
    """Per-class mean of (ResNet101 right - routed right) and its paired standard error."""
    d = np.asarray(ref_right, float) - np.asarray(mix_right, float)
    cnt = np.bincount(labels, minlength=n_classes).astype(float)
    mean = np.bincount(labels, weights=d, minlength=n_classes) / cnt
    ss = np.bincount(labels, weights=d * d, minlength=n_classes) - cnt * mean ** 2
    se = np.sqrt(np.maximum(ss, 0) / np.maximum(cnt - 1, 1) / cnt)
    return mean, se


def worse_classes(drop, se, rule):
    if rule["kind"] == "sig":
        return (drop > rule["value"] * se + 1e-12) & (drop > 0)
    return 100 * drop > rule["value"] + 1e-12


def route_shares(choices, batchings, n, m):
    """n x m: for each image, the share of the repeats it was batched in that sent it to each
    classifier (batchings that drop a remainder leave a few images out of some repeats; images
    never batched get NaN rows)."""
    counts = np.zeros(n * m)
    for ch, bt in zip(choices, batchings):
        counts += np.bincount((bt * m + ch[:, None]).ravel(), minlength=n * m)
    counts = counts.reshape(n, m)
    seen = counts.sum(1, keepdims=True)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(seen > 0, counts / seen, np.nan)


def class_check(shares, labels, correct, ref, val):
    """Val-predicted and real per-class drops for one setting (images never batched are left out)."""
    keep = ~np.isnan(shares[:, 0])
    shares, labels, correct = shares[keep], labels[keep], correct[:, keep]
    m = shares.shape[1]
    cnt = np.bincount(labels, minlength=100).astype(float)
    share_c = np.stack([np.bincount(labels, weights=shares[:, j], minlength=100) for j in range(m)], 1) / cnt[:, None]
    vc = val["correct"].astype(float)
    v_mix = (share_c[val["label"]] * vc.T).sum(1)       # per val image, routed expected right
    v_drop, v_se = class_drop(vc[ref], v_mix, val["label"])
    p_mix = (shares * correct.T).sum(1)                  # per pool image, routed right (mean over repeats)
    p_drop, p_se = class_drop(correct[ref].astype(float), p_mix, labels)
    return dict(share_c=share_c, val_drop=v_drop, val_se=v_se, pool_drop=p_drop, pool_se=p_se)


def batch_outcomes(correct, ref, bt):
    """Per model x batch: images right, both right, rescues, losses (relative to ref)."""
    c = correct[:, bt]                       # models x nb x B
    r = correct[ref][bt][None]               # 1 x nb x B
    return dict(right=c.sum(2), both=(c & r).sum(2), rescue=(c & ~r).sum(2), loss=(~c & r).sum(2))


THRESHOLDS = np.round(np.arange(0.0, 1.0001, 0.005), 3)
POLICIES = ("lambda", "cheapest")


def policy_choices(policy, param, mp, cb, ref):
    """Classifier per batch from the batch-mean scores mp (models x batches).
    lambda:   argmax_j mp_j - param * cost_j / cost_ResNet101
    cheapest: the cheapest classifier predicted right with probability >= param; ResNet101 if none"""
    if policy == "lambda":
        return (mp - param * (cb / cb[ref])[:, None]).argmax(0)
    rank = np.argsort(cb, kind="stable")
    ok = mp[rank] >= param - 1e-12
    return np.where(ok.any(0), rank[ok.argmax(0)], ref)


def judge_path(score, outcomes_list, batchings, cb, ref, router_overhead, cheaper, policy="lambda"):
    """For every setting (lam or threshold): mean over repeats of saves, rescues, losses, right and
    cost, the per-repeat accuracy gap, and the batch choices."""
    means = [score[:, bt].mean(2) for bt in batchings]
    n = batchings[0].size
    rows, last = [], None
    for lam in (LAMBDAS if policy == "lambda" else THRESHOLDS):
        choices = [policy_choices(policy, lam, mp, cb, ref) for mp in means]
        if last is not None and all(np.array_equal(a, b) for a, b in zip(choices, last["choices"])):
            rows.append(dict(last, lam=float(lam)))
            continue
        agg = dict(saves=[], rescues=[], losses=[], right=[], cost=[], gap=[])
        for ch, oc in zip(choices, outcomes_list):
            k = np.arange(len(ch))
            other = ch != ref
            agg["saves"].append((oc["both"][ch, k] * cheaper[ch]).sum())
            agg["rescues"].append((oc["rescue"][ch, k] * other).sum())
            agg["losses"].append((oc["loss"][ch, k] * other).sum())
            agg["right"].append(oc["right"][ch, k].sum())
            agg["cost"].append(cb[ch].sum() + router_overhead * len(ch))
            agg["gap"].append(100 * (agg["rescues"][-1] - agg["losses"][-1]) / n)
        last = dict(lam=float(lam), images=n, choices=choices, gap_repeats=np.asarray(agg["gap"]),
                    **{k: float(np.mean(v)) for k, v in agg.items() if k != "gap"})
        last["accuracy"] = 100 * last.pop("right") / n
        last["gap"] = float(np.mean(agg["gap"]))
        rows.append(last)
    return rows


def breakdown(row, outcomes_list, names, ref, cheaper, shares, labels, val_acc):
    """Per classifier: share of batches, images sent, right %, saves, rescues, losses (per repeat),
    and the classes it is used on most (with its val accuracy there)."""
    m = len(names)
    tot = {k: np.zeros(m) for k in ("batches", "images", "right", "saves", "rescues", "losses")}
    for ch, oc in zip(row["choices"], outcomes_list):
        k = np.arange(len(ch))
        for j in range(m):
            sel = k[ch == j]
            tot["batches"][j] += len(sel)
            tot["right"][j] += oc["right"][j, sel].sum()
            tot["saves"][j] += oc["both"][j, sel].sum() * cheaper[j]
            if j != ref:
                tot["rescues"][j] += oc["rescue"][j, sel].sum()
                tot["losses"][j] += oc["loss"][j, sel].sum()
    r = len(row["choices"])
    tot["images"] = tot["batches"] * (row["images"] // len(row["choices"][0]))
    out = []
    for j in range(m):
        if tot["batches"][j] == 0:
            continue
        per_class = np.bincount(labels, weights=np.nan_to_num(shares[:, j]), minlength=100)
        top = np.argsort(-per_class)[:3]
        out.append(dict(model=names[j], batch_share=float(tot["batches"][j] / tot["batches"].sum()),
                        images=float(tot["images"][j] / r), right_pct=float(100 * tot["right"][j] / tot["images"][j]),
                        saves=float(tot["saves"][j] / r), rescues=float(tot["rescues"][j] / r),
                        losses=float(tot["losses"][j] / r),
                        top_classes=[dict(cls=int(c), images=float(per_class[c]), val_acc=float(val_acc[j, c]))
                                     for c in top if per_class[c] > 0]))
    return out


def family_of(key):
    head, _, tail = key.rpartition("-s")
    return head if tail.isdigit() else key


def run(args):
    pool = load_stage_a(args.stage_a, ("router_train", "router_calibration"))
    val = load_stage_a(args.stage_a, ("classifier_validation",))
    names, correct, labels = pool["names"], pool["correct"], pool["label"]
    require(val["names"] == names, "Classifier order differs between roles")
    require(np.bincount(val["label"], minlength=100).min() > 1, "Classifier-validation lacks some classes")
    ref = names.index(REFERENCE)
    m = len(names)
    val_acc = np.stack([np.bincount(val["label"], weights=val["correct"][j], minlength=100)
                        / np.bincount(val["label"], minlength=100) for j in range(m)])  # models x 100
    rules = [parse_rule(t) for t in args.class_rules]
    require(all(p in POLICIES for p in args.policies), f"Policies must be in {POLICIES}")
    fold = load_folds(args.scores, pool["index"])
    variants = {}
    for path in args.scores:
        prob, rc = load_scores(path, names, pool["index"])
        if isinstance(prob, SetScorer):
            print(f"skip {Path(path).name}: batch-set router has no per-image scores", flush=True)
            continue
        key = Path(path).stem
        variants[(key, "raw")] = (prob, rc)
        variants[(key, "iso")] = (calibrate_iso(prob, correct, fold), rc)
    require(variants, "No per-image router score files given")
    bias = dict(resnet101_val=100 * float(val["correct"][ref].mean()), resnet101_pool=100 * float(correct[ref].mean()))
    report = dict(meta=dict(label="CALIBRATION on the 5k router pool (out-of-fold); test not read; numpy "
                                  "re-analysis of A40-measured predictions and costs",
                            rules=args.class_rules, loss_cap_pct=args.loss_cap, repeats=args.repeats, models=names,
                            batches="shuffled" if args.coherent is None else f"{args.coherent} classes per batch",
                            val_bias=bias, val_images_per_class=int(np.bincount(val["label"]).min())),
                  auroc={}, cells=[])
    for (key, var), (score, _) in variants.items():
        report["auroc"][f"{key}|{var}"] = [None if v is None else float(v)
                                          for v in (auroc(s, c) for s, c in zip(score, correct))]

    for b in BATCHES:
        rng = np.random.default_rng([args.seed, b])
        batchings = batchings_for(labels, b, rng, args.repeats, args.coherent)
        if batchings is None:
            continue
        outcomes = [batch_outcomes(correct, ref, bt) for bt in batchings]
        nb = len(batchings[0])
        for objective in OBJECTIVES:
            cb = pool["costs"][objective][b]
            cheaper = (cb < cb[ref]).astype(float)
            ref_cost = cb[ref] * nb
            for (key, var), (score, rc) in variants.items():
                over = rc[objective].get(b) or 0.0
                for policy in args.policies:
                    rows = judge_path(score, outcomes, batchings, cb, ref, over, cheaper, policy)
                    checks = {}
                    for rule in rules:
                        best = None
                        for r in rows:
                            if args.loss_cap is not None and 100 * r["losses"] / r["images"] > args.loss_cap + 1e-12:
                                continue
                            ck = checks.get(id(r["choices"]))
                            if ck is None:
                                sh = route_shares(r["choices"], batchings, len(labels), m)
                                ck = checks[id(r["choices"])] = dict(class_check(sh, labels, correct, ref, val), shares=sh)
                            if worse_classes(ck["val_drop"], ck["val_se"], rule).sum() > rule["max_worse"]:
                                continue
                            merit = ((r["saves"] + r["rescues"]) / r["cost"], -r["cost"])
                            if best is None or merit > best[0]:
                                best = (merit, r, ck)
                        cell = dict(router=key, family=family_of(key), variant=var, objective=objective, batch=b,
                                    policy=policy, rule=rule["text"], router_cost_per_batch=over if rc[objective] else None)
                        if best is None:
                            cell.update(decision="no setting passes the rule")
                            report["cells"].append(cell)
                            continue
                        _, r, ck = best
                        vw = worse_classes(ck["val_drop"], ck["val_se"], rule)
                        pw = worse_classes(ck["pool_drop"], ck["pool_se"], rule)
                        moved = ck["val_drop"] != 0
                        corr = (float(np.corrcoef(ck["val_drop"][moved], ck["pool_drop"][moved])[0, 1])
                                if moved.sum() > 2 and ck["pool_drop"][moved].std() > 0 and ck["val_drop"][moved].std() > 0
                                else None)
                        worst = np.argsort(-ck["val_drop"])[:5]
                        cell.update(decision="route" if r["cost"] < ref_cost else "ResNet101",
                                    setting=r["lam"], accuracy=r["accuracy"], gap_pp=r["gap"],
                                    val_expected_gap_pp=-100 * float(ck["val_drop"].mean()),
                                    saving_pct=100 * (1 - r["cost"] / ref_cost),
                                    per_1000=dict(saves=1000 * r["saves"] / r["images"],
                                                  rescues=1000 * r["rescues"] / r["images"],
                                                  losses=1000 * r["losses"] / r["images"]),
                                    classes_worse_val=int(vw.sum()), classes_worse_pool=int(pw.sum()),
                                    classes_worse_both=int((vw & pw).sum()), val_pool_drop_corr=corr,
                                    worst_classes=[dict(cls=int(c), val_drop_pp=100 * float(ck["val_drop"][c]),
                                                        val_se_pp=100 * float(ck["val_se"][c]),
                                                        pool_drop_pp=100 * float(ck["pool_drop"][c])) for c in worst],
                                    within_1pp=bool(r["gap"] >= -1.0 and (r["gap_repeats"] >= -1.0).mean() >= 0.8),
                                    breakdown=breakdown(r, outcomes, names, ref, cheaper, ck["shares"], labels, val_acc))
                        report["cells"].append(cell)
        print(f"B={b} done", flush=True)

    # ---------------- markdown
    meta = report["meta"]
    lines = ["# Job 3: per-class calibration from classifier-validation statistics (calibration, 5k pool)", "",
             "CALIBRATION only, out-of-fold; test not read. Numpy re-analysis of A40-measured numbers (deployed "
             "TensorRT predictions, A40 pipeline and router costs). Batches: " + meta["batches"] + ".", "",
             "Rule: each routed calibration image of class c scores val_acc[model, c]; per class, the routed "
             "expected accuracy is compared with ResNet101's val accuracy on that class. `sig:z:k` = a class is "
             "worse when its drop exceeds z paired standard errors (50 val images per class); `drop:X:k` = a class "
             "is worse when its drop exceeds X pp; a setting passes with at most k worse classes. Among passing "
             "settings: most (saves + rescues) per unit of cost. Policy `lambda` = score - lam * relative cost; "
             "`cheapest` = cheapest model whose batch-mean score clears a threshold (ResNet101 if none)"
             + ("" if args.loss_cap is None else f", losses at most {args.loss_cap:g}% of images") + ".", "",
             "Per image vs ResNet101 (real pool outcomes): save = cheaper model chosen, both right; rescue = chosen "
             "right, ResNet101 wrong; loss = chosen wrong, ResNet101 right; gap = (rescues - losses) / images. "
             "'worse classes pool' re-applies the rule to the real pool outcomes (50 images per class); 'r' "
             "correlates val-predicted and real per-class drops. Within 1 pp = headline check only.", "",
             f"Val bias: classifier-validation picked the checkpoints, so its table is optimistic. ResNet101 is "
             f"{bias['resnet101_val']:.2f}% on val vs {bias['resnet101_pool']:.2f}% on the pool "
             f"({bias['resnet101_val'] - bias['resnet101_pool']:+.2f} pp); the other models carry a similar bias, "
             "so per-class drops (differences) are less affected than absolute accuracies.", ""]
    fam_var = sorted({(c["family"], c["variant"]) for c in report["cells"]})
    fam_var_pol = sorted({(c["family"], c["variant"], c["policy"]) for c in report["cells"]})
    lines += ["## Router quality per classifier (AUROC, median over seeds; 0.5 = guessing)", "",
              "| router | variant | " + " | ".join(names) + " |", "|---|---|" + "---|" * len(names)]
    for fam, var in fam_var:
        keys = [k for k in report["auroc"] if family_of(k.split("|")[0]) == fam and k.split("|")[1] == var]
        arr = np.array([[np.nan if v is None else v for v in report["auroc"][k]] for k in keys], float)
        med = [np.nan if np.isnan(col).all() else float(np.nanmedian(col)) for col in arr.T]
        lines.append(f"| {fam} | {var} | " + " | ".join("-" if np.isnan(v) else f"{v:.3f}" for v in med) + " |")
    lines.append("")
    for rule in rules:
        for objective in OBJECTIVES:
            unit = "ms" if objective == "latency" else "mJ"
            lines += [f"## Rule {rule['text']}, {objective} (median over seeds)", "",
                      "| router | variant | policy | B | acc (gap) | val-expected gap | saving | saves / rescues / losses "
                      "per 1000 | worse classes val / pool / both | r | router cost / batch | within 1 pp |",
                      "|---|---|---|---|---|---|---|---|---|---|---|---|"]
            for fam, var, pol in fam_var_pol:
                for b in BATCHES:
                    cs = [c for c in report["cells"] if c["family"] == fam and c["variant"] == var
                          and c["policy"] == pol and c["objective"] == objective and c["batch"] == b and c["rule"] == rule["text"]]
                    if not cs:
                        continue
                    ok = [c for c in cs if "accuracy" in c]
                    if len(ok) < len(cs):
                        lines.append(f"| {fam} | {var} | {pol} | {b} | no setting passes in {len(cs) - len(ok)}/"
                                     f"{len(cs)} seeds: stays on ResNet101 |" + " - |" * 7)
                        continue
                    if all(c["decision"] != "route" for c in ok):
                        lines.append(f"| {fam} | {var} | {pol} | {b} | passing settings are not cheaper than "
                                     "ResNet101: stays on ResNet101 |" + " - |" * 7)
                        continue
                    med = lambda f: float(np.median([f(c) for c in ok]))
                    rs = [c["val_pool_drop_corr"] for c in ok if c["val_pool_drop_corr"] is not None]
                    rc = ok[0]["router_cost_per_batch"]
                    lines.append(
                        f"| {fam} | {var} | {pol} | {b} | {med(lambda c: c['accuracy']):.2f} ({med(lambda c: c['gap_pp']):+.2f}) | "
                        f"{med(lambda c: c['val_expected_gap_pp']):+.2f} | {med(lambda c: c['saving_pct']):.1f}% | "
                        f"{med(lambda c: c['per_1000']['saves']):.0f} / {med(lambda c: c['per_1000']['rescues']):.0f} / "
                        f"{med(lambda c: c['per_1000']['losses']):.0f} | {med(lambda c: c['classes_worse_val']):.0f} / "
                        f"{med(lambda c: c['classes_worse_pool']):.0f} / {med(lambda c: c['classes_worse_both']):.0f} | "
                        f"{'-' if not rs else f'{np.median(rs):.2f}'} | {'-' if rc is None else f'{rc:.3g} {unit}'} | "
                        f"{sum(c['within_1pp'] for c in ok)}/{len(ok)} |")
            lines.append("")
    rule0 = rules[0]["text"]
    lines += [f"## Where each classifier is sent and how it does (rule {rule0}, first seed of each router)", "",
              "Per repeat of the 5k pool: share of batches, images sent, right % on them, saves (s), rescues (r), "
              "losses (l); then the classes it is used on most, with its val accuracy on them; then the 5 classes "
              "with the largest val-predicted drop (val drop ± SE, real pool drop).", ""]
    for fam, var, pol in fam_var_pol:
        for objective in OBJECTIVES:
            for b in BATCHES:
                cs = sorted((c for c in report["cells"] if c["family"] == fam and c["variant"] == var
                             and c["policy"] == pol and c["objective"] == objective and c["batch"] == b and c["rule"] == rule0
                             and "breakdown" in c), key=lambda c: c["router"])
                if not cs:
                    continue
                c = cs[0]
                parts = "; ".join(
                    f"{d['model']} {100 * d['batch_share']:.0f}% ({d['images']:.0f} img, {d['right_pct']:.1f}% right, "
                    f"+{d['saves']:.0f}s +{d['rescues']:.0f}r -{d['losses']:.0f}l; top classes "
                    + ", ".join(f"{t['cls']} ({100 * t['val_acc']:.0f}%)" for t in d["top_classes"]) + ")"
                    for d in c["breakdown"])
                worst = ", ".join(f"{w['cls']} {w['val_drop_pp']:+.0f}±{w['val_se_pp']:.0f} / {w['pool_drop_pp']:+.0f}"
                                  for w in c["worst_classes"])
                lines.append(f"- {c['router']} {var}, {pol} policy, {objective}, B={b}: {parts}. Largest drops: {worst}")
    lines.append("")
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "calibration.json").write_text(json.dumps(report, indent=1, default=float) + "\n")
    (args.output / "calibration.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--stage-a", type=Path, required=True)
    p.add_argument("--scores", type=Path, nargs="+", required=True, help="cross-fit score files (5k pool, with folds)")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--class-rules", nargs="+", default=["sig:1.645:5", "drop:10:5"],
                   help="per-class rules sig:z:k or drop:pp:k (see above)")
    p.add_argument("--policies", nargs="+", default=list(POLICIES),
                   help="lambda (score - lam * cost) and/or cheapest (cheapest model with score >= threshold)")
    p.add_argument("--loss-cap", type=float, default=None, help="optional extra cap on losses, %% of images")
    p.add_argument("--repeats", type=int, default=50)
    p.add_argument("--coherent", type=int, default=None)
    p.add_argument("--seed", type=int, default=0)
    run(p.parse_args(argv))


if __name__ == "__main__":
    sys.exit(main())
