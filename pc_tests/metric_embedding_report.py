"""Report for metric_embedding_routers.py -> artifacts/cluster_routers/metric_embedding/report.md (+ summary.json)."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from pc_tests import routers_v2 as R2

NAMES = R2.NAMES
BATCHES = R2.BATCHES
pct = lambda x: "-" if x is None else f"{x:+.1f}%"


def report(D, OUT):
    top = OUT.parent
    lock = json.loads((OUT / "calibration" / "lock.json").read_text())["locked"]
    rows = json.loads((OUT / "test" / "test_rows.json").read_text())
    diag = json.loads((OUT / "diag.json").read_text())
    meta = json.loads((OUT / "heads" / "heads.json").read_text())
    byk = {}
    for r in rows:
        byk.setdefault(r["key"], {})[r["arm"]] = r
    heads = [h for h in dict.fromkeys(k.split("/")[1] for k in lock if "/" in k)]
    bbs = ["r8w2", "tiny"]
    Ct, Cc = D.correct["test"], D.correct["dev"][:, D.cal]
    L = []
    summ = (top / "summary.md")
    L.append(summ.read_text(encoding="utf-8").rstrip() if summ.exists() else "SUMMARY PENDING")
    L += ["", "## Setup", "",
          "- Bank (9): R18, R34, R50, R101, MNv3-S, MNv3-L, EffB0, ShuffleNetV2 (HPC 128 px checkpoints) + MobileViT-S. "
          "Reference/fallback R101. MobileViT-S cost is an ESTIMATE (R101 cost x PC latency ratio, vit_cost_ratio.json); the "
          "trained MobileViT-S is not on this PC, so no router arm was timed with it. Costs of the other eight are the "
          "measured PC cost table.",
          "- Fingerprint v(x) = [correct_m(x)] over the 9 models; d_ij = weighted mean |y_m(i) - y_m(j)|. Cost-weighted "
          "variant: w_m = rescue rate of m over R101 (P(m right, R101 wrong) on dev 8k) scaled to mean 1 over the eight "
          "non-reference models, w_R101 = 1. The weights came out close to 1 ("
          + ", ".join(f"{k} {v:.2f}" for k, v in meta["weights_cost"].items())
          + "), so reg-cost is nearly identical to reg-plain.",
          "- Backbones are NOT fine-tuned. Frozen ResNet8x2 (128-d) / TinyCNN pre40k (48-d) saved features + max softmax "
          "-> trained MLP trunk (-> 128 -> 32-d embedding z) -> linear head (9 correctness logits). Only trunk and head "
          "are trained (dev 8k, 15% holdout, early stopping on the total loss, seed 42 for the locks; seeds 42-44 for the "
          "diagnostics). alpha = 0 is the control with the identical architecture.",
          "- L = BCE(9 correctness logits) + alpha * L_metric, alpha 0.1 / 1. L_metric: reg (squared error of pair "
          "distance vs d_ij, plain or cost-weighted), trip (triplet, positive = identical fingerprint, negative = "
          "different fingerprint, margin d_an), supcon (supervised contrastive on normalised z, label = fingerprint "
          "pattern, T = 0.1).",
          "- Policy as the direct correctness router: S = p_m - p_R101 + 1, threshold 1 - delta (delta 0..0.30); per image "
          "(sub-batches per model) or one model per request (batch family, B >= 8). Lock on calibration 2k (30 request "
          "draws per B): cheapest setting within 1 pp of R101; fixed models and the MNv3-L->R101 cascade family compete; "
          "a fixed winner is a fallback. Router cost = the timed ResNet8x2 / TinyCNN first stage (router_cost.json, B1-B128); "
          "the 32-d trunk adds negligible cost, not re-timed. The test 10k is a follow-up (seen before), evaluated only after "
          "calibration/lock.json existed (sha-checked).", ""]
    # ---- fixed reference
    L += ["## Fixed models (reference)", "", "| model | calibration 2k acc | test 10k acc | test gap vs R101 |", "|---|---|---|---|"]
    for j in range(R2.N):
        L.append(f"| {NAMES[j]} | {100 * Cc[j].mean():.2f} | {100 * Ct[j].mean():.2f} | {100 * (Ct[j].mean() - Ct[R2.REF].mean()):+.2f} |")
    L.append("")
    # ---- diagnostics
    dr = {}
    for r in diag["rows"]:
        dr.setdefault((r["backbone"], r["head"]), []).append(r)
    L += ["## 1. Does the embedding predict the fingerprint better than the plain head? (calibration 2k)", "",
          "r_z = Pearson r between embedding distance ||z_i - z_j|| (normalised z for supcon) and fingerprint distance on "
          "200k random calibration pairs (plain d / cost-weighted d); r_p = same for the policy head's own output, mean|p_i - p_j|. "
          "Brier / AUROC averaged over the 9 models. Cluster acc = k-means (K=8) cluster of the true calibration fingerprint "
          "predicted from the head output (nearest centroid) / from the embedding (25-NN over dev embeddings); majority rate in "
          "brackets. Mean over seeds 42-44 [min, max of r_z plain].", "",
          "| backbone | head | r_z plain | r_z cost | r_p plain | Brier | AUROC | cluster acc, head | cluster acc, 25-NN z |",
          "|---|---|---|---|---|---|---|---|---|"]
    for bb in bbs:
        for h in heads:
            rs = dr[(bb, h)]
            m = lambda k: float(np.mean([r[k] for r in rs]))
            rz = [r["r_z_plain"] for r in rs]
            L.append(f"| {bb} | {h} | {m('r_z_plain'):.3f} [{min(rz):.3f}, {max(rz):.3f}] | {m('r_z_cost'):.3f} | {m('r_p_plain'):.3f} | "
                     f"{np.mean([np.mean(r['brier']) for r in rs]):.4f} | {np.nanmean([np.nanmean(r['auroc']) for r in rs]):.3f} | "
                     f"{m('cluster_acc_head'):.1f} ({rs[0]['cluster_majority']:.1f}) | {m('cluster_acc_knn'):.1f} |")
    for key, title in (("auroc", "AUROC"), ("brier", "Brier")):
        for bb in bbs:
            L += ["", f"Per-model calibration {title}, {bb}, seed 42:", "", "| head | " + " | ".join(NAMES) + " |",
                  "|---|" + "---|" * R2.N]
            for h in heads:
                r = [x for x in dr[(bb, h)] if x["seed"] == 42][0]
                L.append(f"| {h} | " + " | ".join(f"{v:.3f}" if key == "auroc" else f"{v:.4f}" for v in r[key]) + " |")
    L.append("")
    # ---- lock overview
    L += ["## 2. Locks: routed or fallback, and test follow-up", ""]
    tot = dict(routed=0, n=0)
    L += ["Per head: locks = (B x objective) x family (per image: 12; one model per request: 10). 'Routed' = a routed setting "
          "was the cheapest within the 1 pp calibration budget, ahead of every fixed model; the rest are FALLBACKS to a "
          "fixed classifier. The cascade lock is a separate competitor (table below; 'cheaper' flags routed locks that beat it on calibration). Test numbers are over routed locks only.", "",
          "| backbone | head | locks | routed | fallback | routed missing 1 pp on test | mean test gap (routed) | mean lift vs same-share random mix | "
          "shuffle-added CI above 0 | mean predicted test saving (routed) |", "|---|---|---|---|---|---|---|---|---|---|"]
    summary_json = {}
    for bb in bbs:
        for h in heads:
            ks = [k for k in lock if k.startswith(f"{bb}/{h}/")]
            rt = [byk[k]["locked"] for k in ks if not lock[k]["fallback"]]
            miss = sum(1 for r in rt if r["gap_pp"] < -1.0)
            cia = sum(1 for r in rt if r.get("shuffle_added_ci", [0, 0])[0] > 0)
            tot["routed"] += len(rt); tot["n"] += len(ks)
            f = lambda k: f"{np.mean([r[k] for r in rt if k in r]):+.2f}" if any(k in r for r in rt) else "-"
            sv = f"{np.mean([r['saving_pct'] for r in rt]):+.1f}%" if rt else "-"
            L.append(f"| {bb} | {h} | {len(ks)} | {len(rt)} | {len(ks) - len(rt)} | {miss} | {f('gap_pp')} | {f('lift_vs_random_mix_pp')} | {cia} | {sv} |")
            summary_json[f"{bb}/{h}"] = dict(locks=len(ks), routed=len(rt), fallback=len(ks) - len(rt), miss_1pp_test=miss,
                                            mean_gap=float(np.mean([r["gap_pp"] for r in rt])) if rt else None,
                                            mean_lift_random=float(np.mean([r["lift_vs_random_mix_pp"] for r in rt if "lift_vs_random_mix_pp" in r])) if any("lift_vs_random_mix_pp" in r for r in rt) else None,
                                            shuffle_ci_above_0=cia)
    cas = [byk[k]["locked"] for k in lock if k.startswith("cascade")]
    summary_json["totals"] = dict(router_locks=tot["n"], routed=tot["routed"], fallback=tot["n"] - tot["routed"],
                                  cascade_locks=len(cas), cascade_fallback=sum(1 for r in cas if r["fallback"]))
    for cond, nm in ((lambda h: h == "M-ctrl", "control (alpha=0)"), (lambda h: h != "M-ctrl", "metric heads (alpha>0)")):
        ks = [k for k in lock if "/" in k and cond(k.split("/")[1])]
        fb = sum(1 for k in ks if lock[k]["fallback"])
        summary_json["totals"][nm] = dict(locks=len(ks), fallback=fb)
    L += ["", f"Total: {tot['routed']} of {tot['n']} head locks routed, {tot['n'] - tot['routed']} fell back. "
          f"Cascade-family lock (no head): {summary_json['totals']['cascade_locks'] - summary_json['totals']['cascade_fallback']} "
          f"of {summary_json['totals']['cascade_locks']} routed, {summary_json['totals']['cascade_fallback']} fell back. "
          f"Control: {summary_json['totals']['control (alpha=0)']['fallback']} of {summary_json['totals']['control (alpha=0)']['locks']} fell back; "
          f"metric heads: {summary_json['totals']['metric heads (alpha>0)']['fallback']} of {summary_json['totals']['metric heads (alpha>0)']['locks']}.", ""]
    # cascade lock table
    L += ["### MNv3-L -> R101 cascade lock (the cascade family competing in every lock)", "",
          "| B | obj | cal lock | test gap [CI] | test saving | leave R101 |", "|---|---|---|---|---|---|"]
    for b in BATCHES:
        for o in R2.OBJ:
            r = byk[f"cascade|{b}|{o}"]["locked"]
            L.append(f"| {b} | {o[:3]} | {'FALLBACK ' + str(lock[f'cascade|{b}|{o}']['chosen']['policy']['name']) if r['fallback'] else r['policy']} | "
                     f"{r['gap_pp']:+.2f} [{r['gap_ci'][0]:+.2f}, {r['gap_ci'][1]:+.2f}] | {pct(r['saving_pct'])} | {r['leave_share']:.1f}% |")
    # best per B
    L += ["", "### Best routed lock per B and objective, control vs metric heads", "",
          "Largest calibration saving among routed locks of that group; 'fb' = every lock of the group fell back. "
          "Cell: head / family, test gap, predicted test saving, leave-R101 share.", "",
          "| obj | B | control r8w2 | metric r8w2 | control tiny | metric tiny |", "|---|---|---|---|---|---|"]
    for o in R2.OBJ:
        for b in BATCHES:
            cells = []
            for bb in bbs:
                for grp in ("ctrl", "metric"):
                    best = None
                    for k in lock:
                        if not k.startswith(bb + "/") or lock[k]["fallback"] or lock[k]["batch"] != b or lock[k]["objective"] != o:
                            continue
                        hd = k.split("/")[1]
                        if (hd == "M-ctrl") != (grp == "ctrl"):
                            continue
                        r = byk[k]["locked"]
                        if best is None or r["cal_saving_pct"] > best["cal_saving_pct"]:
                            best = r
                    cells.append("fb" if best is None else f"{best['head'][2:]} {best['family']}: {best['gap_pp']:+.2f} pp, {pct(best['saving_pct'])}, {best['leave_share']:.0f}%")
            L.append(f"| {o[:3]} | {b} | " + " | ".join(cells[0:1] + cells[1:2] + cells[2:3] + cells[3:4]) + " |")
    # detail
    L += ["", "## Every routed lock (test 10k follow-up)", "",
          "gap = test accuracy minus fixed R101 [95% image-bootstrap CI]; saving = predicted PC cost saving vs fixed R101 at the "
          "same B, router cost included (MobileViT-S estimated); random = gap of a random mix of the same choices; lift = gap - "
          "random; shuffle = routed minus difficulty-matched shuffle [CI]; cascade = MNv3-L->R101 at the same share leaving R101 "
          "(gap / saving). 'cheaper' = cheaper than the cascade lock on calibration.", "",
          "| B | obj | backbone | head | family (setting) | cal gap / saving | test gap [CI] | leave R101 | models | test saving | "
          "random-mix gap | lift | shuffle added [CI] | cascade @ share | cheaper |", "|" + "---|" * 15]
    for r in sorted(rows, key=lambda r: (r["batch"], r["objective"], r["router"], r["head"], r["family"])):
        if r["router"] == "cascade" or r["arm"] != "locked" or r["fallback"]:
            continue
        ms = ", ".join(f"{k} {v:.0f}%" for k, v in sorted(r["model_share"].items(), key=lambda kv: -kv[1]) if v >= 1)
        mc = r.get("matched_cascade")
        ci = r.get("shuffle_added_ci", [0, 0])
        L.append(f"| {r['batch']} | {r['objective'][:3]} | {r['router']} | {r['head'][2:]} | {r['family']} ({r['policy']}) | "
                 f"{r['cal_gap_pp']:+.2f} / {pct(r['cal_saving_pct'])} | {r['gap_pp']:+.2f} [{r['gap_ci'][0]:+.2f}, {r['gap_ci'][1]:+.2f}] | "
                 f"{r['leave_share']:.1f}% | {ms} | {pct(r['saving_pct'])} | {r.get('random_mix_gap_pp', 0):+.2f} | "
                 f"{r.get('lift_vs_random_mix_pp', 0):+.2f} | {r.get('shuffle_added_pp', 0):+.2f} [{ci[0]:+.2f}, {ci[1]:+.2f}] | "
                 f"{'-' if not mc else format(mc['gap_pp'], '+.2f') + ' / ' + pct(mc['saving_pct'])} | {'yes' if r['beats_cascade_lock'] else 'no'} |")
    L += ["", "Forced arms (cheapest routed setting inside the budget, evaluated although a fixed model won) are in "
          "routers/test/test_rows.json; they are not counted as routing wins.", ""]
    (top / "report.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    R2.jdump(top / "summary.json", summary_json)
