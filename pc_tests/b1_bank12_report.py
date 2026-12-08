"""Report for the bank12 B1 run -> artifacts/cluster_routers/b1_literature_bank12/report.md (accuracy-only headline, no AUROC/Brier).

Rows come from lock.json (base arms), lock_arms.json (new arms), lock_batch.json (E) and, when the official bank12 predictions exist,
test_rows*.json. Without test rows only calibration columns are filled and the test columns say 'pending'."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from pc_tests import b1_literature as B
from pc_tests import b1_bank12 as K

OUT = K.OUT
SEEDS = (42, 43, 44)


def load(p):
    return json.loads(Path(p).read_text()) if Path(p).exists() else None


def pm(x, d=2):
    return f"{x:+.{d}f}"


def ci(c):
    return f"[{c[0]:+.2f}, {c[1]:+.2f}]"


def shares(r, top=4):
    s = sorted(((k, v) for k, v in r["model_share"].items() if v >= 1 and k != "R101"), key=lambda kv: -kv[1])[:top]
    return ", ".join(f"{k} {v:.0f}%" for k, v in s) or "-"


class Rows:
    def __init__(self):
        self.locks = {}
        for f in ("lock.json", "lock_arms.json"):
            d = load(OUT / f)
            if d:
                self.locks.update(d["locked"])
        self.test = {}
        for f in ("test_rows.json", "test_rows_arms.json"):
            for r in load(OUT / f) or []:
                self.test[(r["key"], r["arm"])] = r
        self.ref_cal = None


def cell(L, T):
    """L = lock entry, T = test row of the locked arm (or None)."""
    c = L["chosen"]
    if L["fallback"]:
        return dict(fb=True, cal_acc=L["ref_acc"], cal_gap=0.0)
    cal = c["cal"]
    o = L["objective"]
    d = dict(fb=False, cal_acc=cal["acc"], cal_gap=cal["gap_pp"], cal_ci=cal["gap_ci"], cal_lift=cal["lift_pp"], cal_lift_ci=cal["lift_ci"],
             leave=cal["leave_share"], shares=shares(cal), sav=cal[f"saving_{o}_a40_pct"])
    if T:
        d.update(test_acc=T["acc"], test_gap=T["gap_pp"], test_ci=T["gap_ci"], lift=T["lift_pp"], lift_ci=T["lift_ci"], t_leave=T["leave_share"],
                 t_shares=shares(T), t_sav=T[f"saving_{o}_a40_pct"])
    return d


def fmt_row(label, rule, o, d, ref_cal, ref_test):
    if d["fb"]:
        return f"| {label} | {rule} | {o[:3]} | {d['cal_acc']:.2f} (+0.00) | pending (= fixed R101) | FB: fixed R101 | 0% | - | 0% | FB |"
    t = (f"{d['test_acc']:.2f} ({pm(d['test_gap'])} {ci(d['test_ci'])})" if "test_acc" in d else "pending (HPC predictions)")
    lift = (f"{pm(d['lift'])} {ci(d['lift_ci'])} (test)" if "lift" in d else f"{pm(d['cal_lift'])} {ci(d['cal_lift_ci'])} (cal)")
    return (f"| {label} | {rule} | {o[:3]} | {d['cal_acc']:.2f} ({pm(d['cal_gap'])} {ci(d['cal_ci'])}) | {t} | {lift} | {d['leave']:.0f}% | "
            f"{d['shares']} | {d['sav']:+.1f}% | no |")


HDR = ("| method | lock | obj | cal acc (gap [CI]) | test acc (gap [CI]) | lift over matched-share random mix [CI] | leave R101 | model shares | "
       "saving after router cost (A40) | fallback |\n|---|---|---|---|---|---|---|---|---|---|")


def best(R, keyfn, seeds=SEEDS):
    """seed-42 lock if routed else the routed seed with the largest calibration saving; returns (L, T, nrouted)."""
    cands = []
    nr = 0
    for s in seeds:
        k = keyfn(s)
        if k in R.locks:
            L = R.locks[k]
            if not L["fallback"]:
                nr += 1
                cands.append((s, L, R.test.get((k, "locked"))))
    if not cands:
        k = keyfn(42)
        return R.locks.get(k), None, 0, None
    s42 = [c for c in cands if c[0] == 42]
    s, L, T = s42[0] if s42 else max(cands, key=lambda c: c[1]["chosen"]["cal"][f"saving_{c[1]['objective']}_a40_pct"])
    return L, T, nr, s


def report():
    R = Rows()
    D = K.patch(K.Data12())
    ref_c = 100 * D.correct["dev"][K.REF, D.cal].mean()
    have_test = bool(R.test)
    meta = load(OUT / "lock_arms.json") or {}
    L = ["# B1 per-image routers on the 12-model bank (bank12), measured A40 costs", "",
         "**Bank: bank12 (12 models), file `artifacts/bank12_v1/bank12_dev.npz`** (R18/34/50/101, MNv3-S/L, EffB0, ShuffleNetV2, ConvNeXt-atto, "
         "ConvNeXt-femto, LCNet-075, MobileViT-S; 128 px CIFAR-100 checkpoints). Costs: `artifacts/bank12_v1/a40_v1/costs_pipeline.json`, "
         "A40, TensorRT FP16, pipeline level, batch 1 (H2D + GPU resize + model + readback); router first stage charged at 14% of the "
         "fixed-R101 cost of the same objective (measured A40 router 0.11-0.13 ms vs 0.89 ms R101 call; same share used for energy). "
         "Routing to a model costs charge + that model's full pipeline cost (the shared upload/resize is counted twice: conservative). "
         "Routing granularity is per image (B1) except arm E; the cascade is not a candidate here.", "",
         f"**Reference / fallback = ResNet101** (best fixed model on the calibration 2k: {ref_c:.2f}%). Fit on val+3k = dev 8k "
         "(15% early-stopping holdout, seeds 42/43/44, seed 42 primary); lock on router_calibration 2k (cheapest policy within 1 pp of the "
         "reference, fixed models compete, fallback is reported as fallback; 'old' = point estimate within 1 pp, 'b90' / 'b95' = lower "
         "image-bootstrap bound (90 / 95%, 1000 resamples) of the calibration gap >= -1 pp). "
         "**The official 10k test set is opened only after locking, as a follow-up comparison (it has been seen before).** "
         + ("Test predictions: " + str(D.test_source) + "." if have_test else
            "**Test status: the bank12 official-test predictions are not on this PC (they come from the HPC script `eeai-bankx/pc_tests/"
            "run_bank12_official.ps1`); all test columns below read 'pending' and only calibration accuracy is shown. Commands to produce them "
            "are in the last section.**"), "",
         "**Resize mismatch (known).** `a40_v1/accuracy.json`: the CPU PIL-resize path (used for training-time validation) and the GPU-resize path "
         "disagree on about 4-5% of images (per-image agreement 95-96%) for MNv3-L, EffB0, ShuffleNetV2 and MobileViT-S (resize_ok = False; "
         "GPU accuracy higher by up to +0.8 pp on classifier_validation, +0.45 pp for EffB0 on calibration). The saved dev logits used here reproduce the "
         "GPU-resize numbers (R101 calibration 87.95 = trt_fp16_gpu column), the same path as the official-test script and the timed A40 pipeline, "
         "so no CPU-resize predictions were used.", ""]

    # ----------------------------------------------------------------- bottom line (filled below)
    base = {k: v for k, v in R.locks.items() if v.get("kind") and not v["kind"].startswith("pol-") and v["kind"] in B.KINDS}
    wins = []
    for k, v in R.locks.items():
        if v["fallback"]:
            continue
        T = R.test.get((k, "locked"))
        c = v["chosen"]["cal"]
        o = v["objective"]
        if have_test and T:
            ok = T["lift_ci"][0] > 0 and T[f"saving_{o}_a40_pct"] > 0 and T["gap_pp"] >= -1
        else:
            ok = c["lift_ci"][0] > 0 and c[f"saving_{o}_a40_pct"] > 0
        if ok:
            wins.append((k, v))
    nl, nr_ = len(R.locks), sum(1 for v in R.locks.values() if not v["fallback"])
    L += ["## Bottom line", "", f"@@BOTTOM@@{nl}@@{nr_}@@{len(wins)}@@", ""]

    # ----------------------------------------------------------------- 7-row table
    L += ["## Seven-method comparison under identical conditions (bank12, A40 costs, B1)", "",
          "One row per method x lock rule x objective: the seed-42 lock (if seed 42 fell back, the routed seed with the largest calibration saving; "
          "'FB' = fixed R101 at every seed, 'n/3' routed seeds in the last table). Calibration columns are the lock split; test columns open "
          "only after locking.", "", HDR]
    seven = [
        ("Baseline: ResNet8x2 + correctness head (BCE)", lambda s, r, o: f"{s}|r8w2|bin|{r}|{o}"),
        ("A: handcrafted features + Taylor kNN chain", None),
        ("B (new): ResNet8x2 features + Taylor kNN chain, paper pool", lambda s, r, o: f"42|taylor|knn|knn-chain|{r}|{o}"),
        ("B (new): ResNet8x2 features + Taylor kNN chain, all 12", lambda s, r, o: f"42|full12|knn|knn-chain|{r}|{o}"),
        ("C: ResNet8x2 + exact expected reward R1 (energy-normalised cost)", lambda s, r, o: f"{s}|full12|C|R1-exact-plain|{r}|{o}"),
        ("C: ... reward R2 (BlockDrop style)", lambda s, r, o: f"{s}|full12|C|R2-exact-plain|{r}|{o}"),
        ("D: C + Taylor complementarity pool, R1", lambda s, r, o: f"{s}|taylor|F-{o}|R1-exact-plain|{r}|{o}"),
        ("D: ... R2", lambda s, r, o: f"{s}|taylor|F-{o}|R2-exact-plain|{r}|{o}"),
        ("F: hardware-aware reward (objective cost + router charge), 12 models, R1", lambda s, r, o: f"{s}|full12|F-{o}|R1-exact-plain|{r}|{o}"),
        ("F: ... R2", lambda s, r, o: f"{s}|full12|F-{o}|R2-exact-plain|{r}|{o}"),
    ]
    for label, fn in seven:
        if fn is None:
            L.append("| A: handcrafted features + Taylor kNN chain (cited, not re-run) | 1 pp lower bound | lat/ene | 79.2-79.9 (-8.0 to -8.8) | not opened | - | "
                     "mostly lcnet_075 (93%) | - | - | FB (all variants; saving would be 69-72% with free features) |")
            continue
        for rule in ("old", "b90", "b95"):
            for o in K.OBJ:
                Lk, T, nr, s = best(R, lambda s_, r=rule, o_=o, fn=fn: fn(s_, r, o_))
                if Lk is None:
                    continue
                d = cell(Lk, T)
                row = fmt_row(label + (f" [{nr}/3 seeds routed]" if not d["fb"] else ""), rule, o, d, ref_c, "84.39?" if False else None)
                L.append(row)
    L += ["", "Row A is cited from `taylor_premodel/bank12_v1/SUMMARY.md` (same bank12 dev logits, same A40 trt_fp16 costs, same val+3k fit and 2k calibration split, "
          "but one fixed policy per variant and the 95% lower-bound rule; every variant failed the budget by about 8 pp and fell back). It was not re-run here "
          "because its conditions already match; its test set was never opened.",
          "Row B: Taylor's chain on the ResNet8x2 features (129-d, min-max scaled with the fit min/max, K = 5 Euclidean, >= 3 votes, chain in Algorithm-1 order, "
          "fallback ResNet101, one policy per objective, no knob). The kNN query itself is not in the A40 charge above; measured on this PC it costs "
          f"{(R.locks.get('42|taylor|knn|knn-chain|old|latency') or {}).get('knn_chain', {}).get('knn_ms_pc', float('nan')):.1f} ms per image (CPU, brute force, 8k x 129), several times the 0.89 ms ResNet101 call; "
          "a deployed version would need a much cheaper index.",
          "Rows C vs F: at B1 the router charge is a constant offset of the cost, so R1 gives the same policy for C and F up to (a) C trains on energy only and is "
          "locked under both objectives, F trains on the objective being locked; (b) in R2 the offset enters the square. Row E (batch aggregation) is in its own section.", ""]

    # ----------------------------------------------------------------- side by side with 9 models
    nine = load(Path(B.ART) / "cluster_routers/b1_literature/test_rows.json") or []
    L += ["## Same variants, 9-model PC-cost bank vs bank12 (A40 costs)", "",
          "9-model columns are the earlier run (test 10k follow-up: 'beat' = routed, lift over random mix CI above 0, saving above 0, test gap >= -1 pp). "
          "Bank12 columns are on CALIBRATION unless test rows exist ('beat' = routed, calibration lift CI above 0, saving above 0), so they are not directly comparable "
          "to the 9-model test counts until the bank12 test predictions are in.", "",
          "| variant | lock | 9-model locks | 9-model routed | 9-model beat (test) | 9-model mean saving of beats | bank12 locks | bank12 routed | bank12 beat | bank12 mean saving of beats | bank12 cal gap < -1 pp (routed) |",
          "|---|---|---|---|---|---|---|---|---|---|---|"]
    g9, g12 = {}, {}
    for r in nine:
        if r["arm"] != "locked":
            continue
        g = g9.setdefault((r["kind"], r["rule"] + ("+shrink" if r["shrink"] else "")), [0, 0, 0, []])
        g[0] += 1
        if not r["fallback"]:
            g[1] += 1
            o = r["objective"]
            if r["lift_ci"][0] > 0 and r[f"saving_{o}_a40_pct"] > 0 and r["gap_pp"] >= -1:
                g[2] += 1; g[3].append(r[f"saving_{o}_a40_pct"])
    for k, v in R.locks.items():
        if not v.get("kind") or v["kind"] not in list(B.KINDS) + [f"pol-{h}-{e}" for h in B.HEADS3 for e in B.EST]:
            continue
        g = g12.setdefault((v["kind"], v["rule"] + ("+shrink" if v["shrink"] else "")), [0, 0, 0, [], 0])
        g[0] += 1
        if not v["fallback"]:
            g[1] += 1
            c = v["chosen"]["cal"]
            o = v["objective"]
            g[4] += c["gap_pp"] < -1
            T = R.test.get((k, "locked"))
            if (T and T["lift_ci"][0] > 0 and T[f"saving_{o}_a40_pct"] > 0 and T["gap_pp"] >= -1) or (not T and c["lift_ci"][0] > 0 and c[f"saving_{o}_a40_pct"] > 0):
                g[2] += 1; g[3].append(c[f"saving_{o}_a40_pct"])
    for key in sorted(set(g9) | set(g12)):
        a, b = g9.get(key, [0, 0, 0, []]), g12.get(key, [0, 0, 0, [], 0])
        ma = f"{np.mean(a[3]):+.1f}%" if a[3] else "-"
        mb = f"{np.mean(b[3]):+.1f}%" if b[3] else "-"
        L.append(f"| {key[0]} | {key[1]} | {a[0]} | {a[1]} | {a[2]} | {ma} | {b[0]} | {b[1]} | {b[2]} | {mb} | {b[4]} |")
    L.append("")

    # ----------------------------------------------------------------- pools
    pools = meta.get("pools", {})
    L += ["## (b) Complementarity pools: 2 / 3 / 5 / 12 (fit on dev 8k only; reference always in the pool)", ""]
    if pools:
        info = meta["pool_info"]["taylor"]
        L += ["Pools: " + "; ".join(f"**{k}** = {', '.join(v)}" for k, v in pools.items() if k != "full12") + ". g = gain-greedy (max oracle-accuracy gain), "
              "c = cost-aware greedy (gain per normalised cost, mean of latency and energy ratio), taylor = Algorithm 1 (most-often-cheapest-correct first, then most errors fixed, stop below 0.5 pp"
              + ("; reference added" if info["reference_added"] else "; reference already selected") + ").", "",
              "Taylor steps (dev 8k): " + ", ".join(f"{s['model']} {s['oracle_acc']:.2f}% (+{s['gain']:.2f})" for s in info["steps"]) + ".", "",
              "Oracle accuracy (best model per image, needs the label: upper bound) vs pool size, reference first then gain-greedy:", "",
              "| size | model added | dev 8k oracle acc | calibration 2k oracle acc |", "|---|---|---|---|"]
        for r in meta["oracle_curve"]:
            L.append(f"| {r['size']} | {r['added']} | {r['dev']:.2f} | {r['cal']:.2f} |")
        L += ["", "Head size: the policy head is Linear(32, 12) for every pool (masked softmax), so the router's own cost does not change with the pool; a smaller pool "
              "only reduces how many engines must be resident / switched.", "",
              "Results per pool (R1 exact reward, objective-matched cost F; seed-42 lock or best routed seed; 'n/3' = routed seeds):", "", HDR]
        for pool in ("full12", "g5", "c5", "taylor", "g3", "c3", "g2", "c2"):
            for tag, nm in (("R1-exact-plain", "R1"), ("R2-exact-plain", "R2"), ("R1-reinforce-factor", "R1 REINFORCE+factor head")):
                for rule in ("old", "b95"):
                    for o in K.OBJ:
                        Lk, T, nr, s = best(R, lambda s_, r=rule, o_=o: f"{s_}|{pool}|F-{o_}|{tag}|{r}|{o_}")
                        if Lk is None:
                            continue
                        L.append(fmt_row(f"pool {pool} {nm} [{nr}/3]", rule, o, cell(Lk, T), ref_c, None))
        L.append("")

    # ----------------------------------------------------------------- batch aggregation
    bt = load(OUT / "test_rows_batch.json") or (load(OUT / "lock_batch.json") or {}).get("rows")
    L += ["## (E) Batch aggregation of the per-image policy (Taylor pool, R1 exact, B32 / B64)", ""]
    if bt:
        L += ["'batch' = mean of the per-image probabilities then ONE model for the whole request; 'sub' = per-image decisions with per-model sub-batches. "
              "Costs from the A40 pipeline table at the request size; router charge 14% of fixed-R101 at that size (assumed to scale); sub-batch costs interpolated. "
              "Seed 42 (or best routed seed). Deep Sets aggregation is in the HPC jobs, not run here.", "",
              "| B | obj | lock | mode | fallback | cal acc | cal gap | lift (cal) | leave | saving | test acc / gap [CI] | test lift [CI] | test saving |", "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for b in (32, 64):
            for o in K.OBJ:
                for rule in ("old", "b95"):
                    for mode in ("batch", "sub"):
                        rs = [r for r in bt if r["batch"] == b and r["objective"] == o and r["rule"] == rule and r["mode"] == mode]
                        r = next((x for x in rs if x["seed"] == 42 and not x["fallback"]), None) or next((x for x in rs if not x["fallback"]), None) or next((x for x in rs if x["seed"] == 42), None)
                        if r is None:
                            continue
                        c = r["cal"]
                        t = r.get("test")
                        if r["fallback"]:
                            L.append(f"| {b} | {o[:3]} | {rule} | {mode} | FB (best fixed in budget: {r['best_fixed']}, saving {r['best_fixed_saving']:+.1f}%) | - | - | - | - | - | - | - | - |")
                            continue
                        tt = f"{t['acc']:.2f} / {pm(t['gap'])} {ci(t['gap_ci'])}" if t else "pending"
                        tl = f"{pm(t['lift'])} {ci(t['lift_ci'])}" if t else "pending"
                        ts = f"{t['saving']:+.1f}%" if t else "pending"
                        L.append(f"| {b} | {o[:3]} | {rule} | {mode} | no | {c['acc']:.2f} | {pm(c['gap'])} | {pm(c['lift'])} | {c['leave']:.0f}% | {c['saving']:+.1f}% | {tt} | {tl} | {ts} |")
        L.append("")
    return L


TEST_CMD = r"""
## Producing the bank12 official test predictions (needed for every 'pending' cell)

The twelve bank12 checkpoints live on the HPC; the inference-only worker `eeai-bankx/pc_tests/bank12_official_predictions.py` writes one top-1
prediction archive (GPU resize + fp16 autocast, the same path as the dev logits). It does not read any router lock. Run from your own PowerShell
(I do not SSH for you):

```powershell
powershell -ExecutionPolicy Bypass -File C:\Users\Eren\Desktop\tez\eeai-bankx\pc_tests\run_bank12_official.ps1
```

It leaves `bank12official_<id>.zip` in `eeai-bankx\artifacts\bank12_overlap_rank_v1\`. Then run the three test stages (they check the lock file hashes
first and refuse to run if a locked file changed):

```powershell
cd C:\Users\Eren\Desktop\tez\eeai-pcrun
python -m pc_tests.b1_bank12 test
python -m pc_tests.b1_bank12_arms test
python -m pc_tests.b1_bank12_batch test
python -c "from pc_tests import b1_bank12_report as R; R.main()"
```
"""


def main():
    L = report()
    bottom = (OUT / "bottom.md")
    txt = "\n".join(L)
    import re
    txt = re.sub(r"@@BOTTOM@@.*?@@\d+@@", bottom.read_text(encoding="utf-8") if bottom.exists() else "(bottom line pending)", txt, flags=re.S)
    txt += "\n" + TEST_CMD + "\n## Appendix\n\nPer-head calibration diagnostics (AUROC / Brier, not results) are in `work/fit_*_*.json` and are deliberately not summarised here.\n"
    (OUT / "report.md").write_text(txt, encoding="utf-8")
    print("report written", len(txt))


if __name__ == "__main__":
    main()
