"""Report for b1_literature.py -> artifacts/cluster_routers/b1_literature/report.md (+ summary.json)."""
from __future__ import annotations

import json

import numpy as np

from pc_tests import b1_literature as B

KIND_LABEL = {"bin": "bin (control = previous B1 router)", "prob": "prob (true-class prob.)", "lmargin": "lmargin (log-prob margin vs R101)",
              "knn10": "knn10 (smoothed corr., k=10)", "knn30": "knn30 (smoothed corr., k=30)"}


def lab(kind):
    if kind in KIND_LABEL:
        return KIND_LABEL[kind]
    _, head, est = kind.split("-")
    return f"policy {est} / {head} head"


def pm(x, d=2):
    return f"{x:+.{d}f}"


def ci(c, d=2):
    return f"[{c[0]:+.{d}f}, {c[1]:+.{d}f}]"


def ms(r):
    return ", ".join(f"{k} {v:.0f}%" for k, v in sorted(r["model_share"].items(), key=lambda kv: -kv[1]) if v >= 1 and k != "R101") or "-"


def report(D):
    out = B.OUT
    lock = json.loads((out / "lock.json").read_text())["locked"]
    rows = json.loads((out / "test_rows.json").read_text())
    by = {}
    for r in rows:
        by.setdefault((r["backbone"], r["kind"], r["rule"] + ("+shrink" if r["shrink"] else ""), r["objective"]), {}).setdefault(r["seed"], {})[r["arm"]] = r
    metas = {(s, bb): json.loads((B.WORK / f"fit_{s}_{bb}.json").read_text()) for s in B.SEEDS for bb in B.BBS}

    def beats(r):
        return (not r["fallback"]) and r["lift_ci"][0] > 0 and r["saving_a40_pct"] > 0 and r["gap_pp"] >= -1.0

    L = ["# B1 per-image routers from the literature (soft targets, conservative locking, utility-trained policy)", "",
         "9-model bank (eight 128 px HPC checkpoints + MobileViT-S, ResNet101 reference / fallback), batch size 1, one model per image, "
         "all nine models eligible. PC cost model (RTX 2060 cost table, MobileViT-S costs estimated by the PC latency ratio). "
         "Frozen ResNet8x2 (128-d) / TinyCNN-pre40k (48-d) features; only an MLP trunk + head is trained. Routing granularity is open; "
         "the cascade is not a candidate here.", ""]
    # ----------------------------------------------------------------- verdict
    allrows = [r for r in rows if r["arm"] == "locked"]
    routed = [r for r in allrows if not r["fallback"]]
    win = [r for r in routed if beats(r)]
    win42 = [r for r in win if r["seed"] == 42]
    L += ["## Bottom line", ""]
    L += [f"- Locks: {len(allrows)} (seed x backbone x head x lock rule x objective); {len(routed)} routed, {len(allrows) - len(routed)} fell back to fixed "
          f"R101 ({100 * (len(allrows) - len(routed)) / len(allrows):.0f}%). Fallbacks are reported as fallbacks, not as routing wins.",
          f"- A routed lock 'beats the random mix after router cost' only if the 95% image-bootstrap CI of its lift over the matched-share random mix "
          f"is above 0 AND its predicted saving with the A40-share router cost is above 0 (the random mix itself is charged no router) AND its test gap vs R101 is >= -1 pp (point estimate): "
          f"{len(win)} of {len(routed)} routed locks (seed 42: {len(win42)} of {sum(1 for r in routed if r['seed'] == 42)})."]
    inb = win
    nb = [r for r in routed if r["lift_ci"][0] > 0 and r["saving_a40_pct"] > 0 and r["gap_pp"] < -1.0]
    L += [f"  A further {len(nb)} routed locks have lift CI above 0 and positive saving but MISS the 1 pp budget on test (calibration lock did not replicate); they are not counted."]
    L += ["", "By variant (all seeds, backbones, objectives): locks / routed / beat (rule above) / mean saving A40 of the beats (latency-or-energy of the lock objective).", "",
          "| variant | lock rule | locks | routed | test gap < -1 pp | beat | mean saving (beats) |", "|---|---|---|---|---|---|---|"]
    grp = {}
    for r in allrows:
        g = grp.setdefault((r["kind"], r["rule"] + ("+shrink" if r["shrink"] else "")), [0, 0, 0, 0, []])
        g[0] += 1
        if not r["fallback"]:
            g[1] += 1; g[2] += r["gap_pp"] < -1.0
        if beats(r):
            g[3] += 1; g[4].append(r[f"saving_{r['objective']}_a40_pct"])
    for (k, rl), g in sorted(grp.items()):
        L.append(f"| {lab(k)} | {rl} | {g[0]} | {g[1]} | {g[2]} | {g[3]} | {np.mean(g[4]):+.1f}% |" if g[4] else f"| {lab(k)} | {rl} | {g[0]} | {g[1]} | {g[2]} | {g[3]} | - |")
    if win:
        best = sorted(win, key=lambda r: -r["saving_a40_pct"])[:5]
        L += ["- Largest-saving locks that beat the random mix:", ""]
        L += ["| seed | bb | variant | lock | obj | test gap [CI] | lift [CI] | leave R101 | saving (A40 router) |", "|---|---|---|---|---|---|---|---|---|"]
        for r in best:
            L.append(f"| {r['seed']} | {r['backbone']} | {lab(r['kind'])} | {r['rule']}{'+shrink' if r['shrink'] else ''} | {r['objective'][:3]} | "
                     f"{pm(r['gap_pp'])} {ci(r['gap_ci'])} | {pm(r['lift_pp'])} {ci(r['lift_ci'])} | {r['leave_share']:.1f}% | {r['saving_a40_pct']:+.1f}% |")
    L += ["", "Cost caveat (applies to every saving below): the established routers_v2 convention charges the router at B1 plus the "
          "cost table's 'sub' call of the chosen model. For ResNet101 that call costs more than the fixed R101 first stage "
          "(32.7 vs 25.1 ms, 939 vs 661 mJ), so every image kept on R101 pays a penalty before any saving starts; "
          "'direct-call' savings (chosen model's fixed first-stage cost + router) are in the detail table.", ""]

    # ----------------------------------------------------------------- summary table
    L += ["## Summary (seed-42 lock; 'seeds' = the three training seeds 42-44)", "",
          "gap = accuracy minus fixed R101 (pp). cal = calibration 2k, test = test 10k follow-up (seen before), CI = 95% image bootstrap. "
          "lift = routed minus matched-share random mix (the same per-image model usage shuffled over images, no router cost), CI = image "
          "bootstrap; 'lift seeds' = min..max of the test lift over the routed seeds (n routed of 3), a seed range, not a CI. "
          "saving = predicted saving vs fixed R101 for the lock objective, router cost included (A40-share / PC-timed). "
          "FB = fell back to fixed R101 (the forced arm, i.e. the cheapest routed policy inside the budget, is shown in the detail).", ""]
    hdr = ("| variant | bb | lock | obj | cal gap | cal lift | test gap [CI] | lift over random mix [CI] | lift seeds | leave R101 | model shares (non-R101) | "
           "saving A40 / PC | fallback |\n|---|---|---|---|---|---|---|---|---|---|---|---|---|")

    def table(filter_fn, title):
        T = [f"### {title}", "", hdr]
        for (bb, kind, rule, o), sd in sorted(by.items(), key=lambda kv: (kv[0][1], kv[0][0], kv[0][2], kv[0][3])):
            if not filter_fn(kind, rule):
                continue
            r = sd[42]["locked"]
            rs = [sd[s]["locked"] for s in B.SEEDS if s in sd and not sd[s]["locked"]["fallback"]]
            lseed = (f"{min(x['lift_pp'] for x in rs):+.2f}..{max(x['lift_pp'] for x in rs):+.2f} ({len(rs)}/3)" if rs else "- (0/3)")
            if r["fallback"]:
                fo = sd[42].get("forced")
                T.append(f"| {lab(kind)} | {bb} | {rule} | {o[:3]} | {pm(r['cal_gap_pp'])} | - | {pm(r['gap_pp'])} {ci(r['gap_ci'])} | FB (R101) | {lseed} | "
                         f"{r['leave_share']:.0f}% | - | - | FB |")
            else:
                T.append(f"| {lab(kind)} | {bb} | {rule} | {o[:3]} | {pm(r['cal_gap_pp'])} | {pm(r['cal']['lift_pp'])} | {pm(r['gap_pp'])} {ci(r['gap_ci'])} | "
                         f"{pm(r['lift_pp'])} {ci(r['lift_ci'])} | {lseed} | {r['leave_share']:.1f}% | {ms(r)} | "
                         f"{r[f'saving_{o}_a40_pct']:+.1f}% / {r[f'saving_{o}_pc_pct']:+.1f}% | no |")
        return T + [""]

    L += table(lambda k, rl: k in B.KINDS and rl == "old", "Experiment 1: soft-target heads (old budget-edge lock, no shrinkage)")
    L += table(lambda k, rl: k.startswith("pol-") and rl == "old", "Experiment 3: utility-trained policies (lambda grid from the cross-fit fold, old lock)")
    L += table(lambda k, rl: k in B.KINDS and rl != "old", "Experiment 2: conservative locks and shrinkage, all heads")

    # ----------------------------------------------------------------- exp 2 side by side
    L += ["## Experiment 2: does the calibration lift replicate on test?", "",
          "Per head and lock rule, averaged over the routed seeds (n of 3 routed; fallback seeds excluded): calibration lift over the random mix "
          "vs test lift, calibration vs test gap, and how many routed seeds miss the 1 pp budget on test (point estimate). A lock that "
          "replicates has test lift close to calibration lift.", "",
          "| bb | head | obj | lock | routed seeds | cal gap | test gap | cal lift | test lift | test gap < -1 pp | mean leave R101 | mean saving A40 |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for (bb, kind, rule, o), sd in sorted(by.items(), key=lambda kv: (kv[0][1], kv[0][0], kv[0][3], kv[0][2])):
        if kind not in B.KINDS:
            continue
        rs = [sd[s]["locked"] for s in B.SEEDS if s in sd and not sd[s]["locked"]["fallback"]]
        if not rs:
            L.append(f"| {bb} | {kind} | {o[:3]} | {rule} | 0/3 | all fell back | | | | | | |")
            continue
        L.append(f"| {bb} | {kind} | {o[:3]} | {rule} | {len(rs)}/3 | {np.mean([x['cal']['gap_pp'] for x in rs]):+.2f} | {np.mean([x['gap_pp'] for x in rs]):+.2f} | "
                 f"{np.mean([x['cal']['lift_pp'] for x in rs]):+.2f} | {np.mean([x['lift_pp'] for x in rs]):+.2f} | "
                 f"{sum(x['gap_pp'] < -1 for x in rs)}/{len(rs)} | {np.mean([x['leave_share'] for x in rs]):.1f}% | {np.mean([x[f'saving_{o}_a40_pct'] for x in rs]):+.1f}% |")
    L.append("")
    # aggregate old vs conservative
    agg = {}
    for (bb, kind, rule, o), sd in by.items():
        if kind not in B.KINDS:
            continue
        for s, v in sd.items():
            r = v["locked"]
            a = agg.setdefault(rule, dict(n=0, routed=0, miss=0, cal=[], test=[]))
            a["n"] += 1
            if not r["fallback"]:
                a["routed"] += 1
                a["miss"] += r["gap_pp"] < -1
                a["cal"].append(r["cal"]["lift_pp"]); a["test"].append(r["lift_pp"])
    L += ["Aggregate over all score heads, backbones, objectives and seeds:", "",
          "| lock rule | locks | routed | test gap < -1 pp (of routed) | mean cal lift (routed) | mean test lift (routed) |", "|---|---|---|---|---|---|"]
    for rule, a in sorted(agg.items()):
        L.append(f"| {rule} | {a['n']} | {a['routed']} | {a['miss']} | {np.mean(a['cal']) if a['cal'] else float('nan'):+.2f} | "
                 f"{np.mean(a['test']) if a['test'] else float('nan'):+.2f} |")
    L.append("")

    # ----------------------------------------------------------------- diagnostics
    L += ["## Calibration diagnostics (router_calibration 2k; seeds 42/43/44)", "",
          "AUROC = mean over the eight non-R101 models of AUROC(score, correct); Brier = mean squared error of the score against correctness "
          "(only meaningful for bin / knn heads; for prob the score is a true-class probability); MSE = against the head's own target.", "",
          "| bb | head | AUROC (seeds) | Brier vs correctness | MSE vs own target | shrink slope lambda (mean over models, seeds) |", "|---|---|---|---|---|---|"]
    for bb in B.BBS:
        for kind in B.KINDS:
            m = [metas[(s, bb)][kind] for s in B.SEEDS]
            br = [x["brier_vs_correct"] for x in m]
            au = " / ".join("%.3f" % x["auroc_cal_mean"] for x in m)
            bs = "-" if br[0] is None else " / ".join("%.4f" % x for x in br)
            mse = " / ".join("%.4f" % x["mse_vs_own_target"] for x in m)
            sl = " / ".join("%.2f" % np.mean(list(x["shrink_lam"].values())) for x in m)
            L.append("| %s | %s | %s | %s | %s | %s |" % (bb, kind, au, bs, mse, sl))
    L += ["", "Cross-fit operating points used to choose the lambda grid of Experiment 3 (exact-expectation policy, 5-fold on dev 8k, seed 42): "
          "OOF gap vs R101 (pp) / share leaving R101.", ""]
    for bb in B.BBS:
        for o in B.OBJ:
            for head in B.HEADS3:
                m = metas[(42, bb)]
                oo = m[f"policy/{o}/{head}/oof"]
                L.append(f"- {bb} {o} {head}: " + ", ".join(f"{l}: {v[0]:+.2f}/{100 * v[1]:.0f}%" for l, v in oo.items()) + f" -> grid {m[f'policy/{o}/{head}/grid']}")
    L.append("")

    # ----------------------------------------------------------------- detail
    L += ["## Detail: every locked policy, seed 42 (and forced arms of fallbacks)", "",
          "saving columns: lock objective, A40-share router / PC-timed router / direct-call basis (A40 share) / no router charge. "
          "shuffle = routed minus difficulty-matched shuffle control.", "",
          "| bb | variant | lock | obj | arm | policy | cal gap | test gap | lift | shuffle added [CI] | leave | sav A40 | sav PC | sav direct | sav no router | other objective sav (A40) |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in sorted(rows, key=lambda r: (r["kind"], r["backbone"], r["rule"], r["objective"], r["arm"])):
        if r["seed"] != 42:
            continue
        o = r["objective"]
        o2 = [x for x in B.OBJ if x != o][0]
        L.append(f"| {r['backbone']} | {lab(r['kind'])} | {r['rule']}{'+shrink' if r['shrink'] else ''} | {o[:3]} | {r['arm']}{' (FB)' if r['fallback'] and r['arm'] == 'locked' else ''} | "
                 f"{r['policy']} | {pm(r['cal_gap_pp'])} | {pm(r['gap_pp'])} | {pm(r['lift_pp'])} | {pm(r['shuffle_added_pp'])} {ci(r['shuffle_added_ci'])} | "
                 f"{r['leave_share']:.1f}% | {r['saving_a40_pct']:+.1f}% | {r['saving_pc_pct']:+.1f}% | {r['saving_direct_a40_pct']:+.1f}% | "
                 f"{r['saving_nocharge_pct']:+.1f}% | {r[f'saving_{o2}_a40_pct']:+.1f}% |")
    (out / "report_tables.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    B.jdump(out / "summary.json", dict(locks=len(allrows), routed=len(routed), beat_random_mix_after_router_cost=len(win),
                                       beat_seed42=len(win42), within_1pp_and_beat=len(inb)))
