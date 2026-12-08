"""Accuracy table for the 9-model B1 literature run (calibration / test accuracy, no AUROC). Also moves the diagnostics section of report.md to an appendix."""
import json
import numpy as np
from pc_tests import b1_literature as B

D = B.Data()
out = B.OUT
rows = [r for r in json.load(open(out / "test_rows.json")) if r["arm"] == "locked"]
Ct, Cd = D.correct["test"], D.correct["dev"]
ref_t = 100 * Ct[B.REF].mean()
ref_c = 100 * Cd[B.REF][D.cal].mean()
L = ["# Accuracy table, 9-model bank, B1 (old PC cost model)", "",
     "Accuracies in %. cal = router_calibration 2k (lock split), test = official 10k test (opened only after locking; follow-up, seen before). "
     f"Reference = fixed ResNet101: cal {ref_c:.2f}, test {ref_t:.2f}. Gap = accuracy minus R101 (pp); CI = 95% image bootstrap. "
     "One row per (variant, lock rule): seed-42 lock, backbone/objective chosen as the routed seed-42 lock with the largest saving (FB = fixed R101, no routed lock; for those rows the last-but-one column shows what seeds 43/44 locked, as test gap (test acc, share leaving R101, saving)). "
     "'test gap, seeds' = the same (backbone, objective) over seeds 42/43/44 ('FB' where that seed fell back).", "",
     "## Fixed models", "", "| model | cal acc | cal gap | test acc | test gap |", "|---|---|---|---|---|"]
for j in range(B.N):
    ca, ta = 100 * Cd[j][D.cal].mean(), 100 * Ct[j].mean()
    L.append(f"| {B.NAMES[j]} | {ca:.2f} | {ca - ref_c:+.2f} | {ta:.2f} | {ta - ref_t:+.2f} |")
L += ["", "## Routed variants", "",
      "| variant | lock | bb | obj | cal acc | cal gap | test acc | test gap [CI] | leave R101 | saving (A40-share router) | test gap, seeds 42/43/44 | fallback |",
      "|---|---|---|---|---|---|---|---|---|---|---|---|"]
by = {}
for r in rows:
    by.setdefault((r["kind"], r["rule"] + ("+shrink" if r["shrink"] else "")), {}).setdefault((r["backbone"], r["objective"]), {})[r["seed"]] = r
for (kind, rule), d in sorted(by.items()):
    cand = [(k, v) for k, v in d.items() if not v[42]["fallback"]]
    if cand:
        k, v = max(cand, key=lambda kv: kv[1][42][f"saving_{kv[0][1]}_a40_pct"])
        r = v[42]
        sg = " / ".join("FB" if v[s]["fallback"] else f"{v[s]['gap_pp']:+.2f}" for s in B.SEEDS)
        L.append(f"| {kind} | {rule} | {k[0]} | {k[1][:3]} | {r['cal']['acc']:.2f} | {r['cal']['gap_pp']:+.2f} | {r['acc']:.2f} | {r['gap_pp']:+.2f} [{r['gap_ci'][0]:+.2f}, {r['gap_ci'][1]:+.2f}] | "
                 f"{r['leave_share']:.0f}% | {r[f'saving_{k[1]}_a40_pct']:+.1f}% | {sg} | no |")
    else:
        anyr = [(k, v) for k, v in d.items() if any(not x["fallback"] for x in v.values())]
        if anyr:
            k, v = max(anyr, key=lambda kv: sum(not x["fallback"] for x in kv[1].values()))
            sg = " / ".join("FB" if v[s]["fallback"] else f"{v[s]['gap_pp']:+.2f} (acc {v[s]['acc']:.2f}, {v[s]['leave_share']:.0f}%, {v[s][f'saving_{k[1]}_a40_pct']:+.1f}%)" for s in B.SEEDS)
            L.append(f"| {kind} | {rule} | {k[0]} | {k[1][:3]} | {ref_c:.2f} | +0.00 | {ref_t:.2f} | +0.00 | 0% | 0% | {sg} | FB at seed 42 |")
        else:
            L.append(f"| {kind} | {rule} | - | - | {ref_c:.2f} | +0.00 | {ref_t:.2f} | +0.00 | 0% | 0% | - | FB (all seeds, backbones, objectives) |")
(out / "accuracy_table.md").write_text("\n".join(L) + "\n", encoding="utf-8")

# move the diagnostics section to an appendix in report.md
p = out / "report.md"
s = p.read_text(encoding="utf-8")
if "## Calibration diagnostics" in s and "## Appendix: diagnostics" not in s:
    a = s.index("## Calibration diagnostics")
    b = s.index("## Detail: every locked policy")
    diag = s[a:b].replace("## Calibration diagnostics", "## Appendix: diagnostics (AUROC / Brier; not a result)")
    s = s[:a] + s[b:] + "\n" + diag
    p.write_text(s, encoding="utf-8")
print("\n".join(L))
