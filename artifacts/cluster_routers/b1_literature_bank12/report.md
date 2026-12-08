# B1 per-image routers on the 12-model bank (bank12), measured A40 costs

**Bank: bank12 (12 models), file `artifacts/bank12_v1/bank12_dev.npz`** (R18/34/50/101, MNv3-S/L, EffB0, ShuffleNetV2, ConvNeXt-atto, ConvNeXt-femto, LCNet-075, MobileViT-S; 128 px CIFAR-100 checkpoints). Costs: `artifacts/bank12_v1/a40_v1/costs_pipeline.json`, A40, TensorRT FP16, pipeline level, batch 1 (H2D + GPU resize + model + readback); router first stage charged at 14% of the fixed-R101 cost of the same objective (measured A40 router 0.11-0.13 ms vs 0.89 ms R101 call; same share used for energy). Routing to a model costs charge + that model's full pipeline cost (the shared upload/resize is counted twice: conservative). Routing granularity is per image (B1) except arm E; the cascade is not a candidate here.

**Reference / fallback = ResNet101** (best fixed model on the calibration 2k: 87.95%). Fit on val+3k = dev 8k (15% early-stopping holdout, seeds 42/43/44, seed 42 primary); lock on router_calibration 2k (cheapest policy within 1 pp of the reference, fixed models compete, fallback is reported as fallback; 'old' = point estimate within 1 pp, 'b90' / 'b95' = lower image-bootstrap bound (90 / 95%, 1000 resamples) of the calibration gap >= -1 pp). **The official 10k test set is opened only after locking, as a follow-up comparison (it has been seen before).** **Test status: the bank12 official-test predictions are not on this PC (they come from the HPC script `eeai-bankx/pc_tests/run_bank12_official.ps1`); all test columns below read 'pending' and only calibration accuracy is shown. Commands to produce them are in the last section.**

**Resize mismatch (known).** `a40_v1/accuracy.json`: the CPU PIL-resize path (used for training-time validation) and the GPU-resize path disagree on about 4-5% of images (per-image agreement 95-96%) for MNv3-L, EffB0, ShuffleNetV2 and MobileViT-S (resize_ok = False; GPU accuracy higher by up to +0.8 pp on classifier_validation, +0.45 pp for EffB0 on calibration). The saved dev logits used here reproduce the GPU-resize numbers (R101 calibration 87.95 = trt_fp16_gpu column), the same path as the official-test script and the timed A40 pipeline, so no CPU-resize predictions were used.

## Bottom line

**Status: calibration only. Nothing here is a test result yet.** The bank12 official-test predictions are produced by an HPC job that I do not run for you (command at the bottom); every "test" cell says pending. The 9-model run showed what calibration alone misleads about: its old-lock policies had calibration gaps of about -0.9 pp and lost 1.2-2.4 pp on test. Treat every bank12 calibration number below the same way until the test stage has run.

Does anything beat the matched-share random mix after router cost, on bank12? **Not yet shown.** On calibration:

- 912 locks (3 seeds x arms x lock rule x objective, ResNet8x2 and TinyCNN heads, pools, kNN chain); 505 routed, 407 fell back to fixed R101 (fallback, not a win).
- **Correctness / soft-target heads (bin, prob, lmargin, knn10, knn30) with the old budget-edge lock** route a lot (109 of 120 locks) and have calibration lift over the random mix of +1 to +3 pp at about 80% leaving R101 and +25-37% saving (baseline bin head: -0.95 pp calibration gap, +34.6% latency saving, lift +2.89 [+1.98, +3.83]). This is the pattern that did not replicate on test in the 9-model run, so I do not call it a win.
- **The same heads with the conservative bootstrap lock** (b90 / b95) keep the calibration gap within about -0.5 pp but route far less (68 / 47 of 120) with +1-16% savings and mostly lift CIs that include 0 (bin: 1/3 seeds routed at b90, saving +0.4%, lift +0.18 [-0.44, +0.75]).
- **Utility-trained policies (exact expected reward R1, REINFORCE + factorised head, any pool)** almost always collapse into a mix of R101 and ONE cheaper model: 180 of 217 routed pool-arm locks send at least 90% of the non-R101 traffic to a single model, mostly ResNet50. Their lift over the matched-share random mix is about 0 (for example full 12-model R1: -0.07 [-0.74, +0.59] at 62% leaving R101, +14% saving), i.e. no better than splitting traffic at random between R101 and R50. So the expected-reward loss does not find image-dependent routing on frozen ResNet8x2 features; it finds a cheap constant mix.
- **R2 (BlockDrop-style 1 - cost^2 / -gamma) never routes**: every pool and every gamma fell back to R101 except one g5 lock (R2, latency, 1/3 seeds). The reward makes the reference model dominate once the router charge and any lock budget are applied.
- **Complementarity pools:** the greedy pools are what you expect (R101 + MobileViT-S + ResNet50 ...: oracle accuracy 87.95 -> 91.95 -> 94.0 -> 95.15 -> 95.8% for 1-5 models on calibration; the Taylor rule selects LCNet-075, R101, R50, MViT-S, R34, the same five models as the separate Taylor replication). Pool size 12 -> 5 -> 3 changed the results little; **the one pool with real lift is the cost-aware 3-model pool {R101, LCNet-075, ResNet18}**: lift +0.9 to +1.7 pp (CI above 0) at 21-52% leaving R101 and +2 to +22% saving, but only 1-2 of 3 seeds route.
- **Taylor kNN chain on ResNet8x2 features (B)** fell back in all 12 locks (calibration accuracy about 8 pp under R101, like the handcrafted-feature version in row A); the kNN query itself would also cost about 1.5 ms per image on this PC (more than the 0.89 ms R101 call).
- **Batch aggregation (E, B32/B64):** one decision per batch from the mean of the per-image policy gives +11-19% predicted saving at -0.7 to -1.0 pp calibration gap and lift about 0.1 pp (again a R101/R50 mix); per-image decisions with sub-batches only save +1-2% under the interpolated sub-batch cost model.

Honest summary: on calibration the strongest-looking arms are the old-lock correctness/soft-target heads (large lift, but likely not budget-safe on test) and the 3-model cost-aware pool (modest saving, real lift on calibration, seed-dependent). The new reward-based policy and pool selection ideas, on their own, do not beat a random mix. The decisive evidence (test accuracy gap and test lift for these locks) needs the bank12 test predictions.
187@@

## Seven-method comparison under identical conditions (bank12, A40 costs, B1)

One row per method x lock rule x objective: the seed-42 lock (if seed 42 fell back, the routed seed with the largest calibration saving; 'FB' = fixed R101 at every seed, 'n/3' routed seeds in the last table). Calibration columns are the lock split; test columns open only after locking.

| method | lock | obj | cal acc (gap [CI]) | test acc (gap [CI]) | lift over matched-share random mix [CI] | leave R101 | model shares | saving after router cost (A40) | fallback |
|---|---|---|---|---|---|---|---|---|---|
| Baseline: ResNet8x2 + correctness head (BCE) [3/3 seeds routed] | old | lat | 87.00 (-0.95 [-2.15, +0.25]) | pending (HPC predictions) | +2.89 [+1.98, +3.83] (cal) | 84% | LCNet 23%, R50 22%, R34 16%, R18 15% | +34.6% | no |
| Baseline: ResNet8x2 + correctness head (BCE) [3/3 seeds routed] | old | ene | 87.05 (-0.90 [-2.10, +0.25]) | pending (HPC predictions) | +3.08 [+2.15, +4.09] (cal) | 84% | LCNet 23%, R50 21%, R34 16%, R18 14% | +37.5% | no |
| Baseline: ResNet8x2 + correctness head (BCE) [1/3 seeds routed] | b90 | lat | 87.40 (-0.55 [-1.20, +0.05]) | pending (HPC predictions) | +0.18 [-0.44, +0.75] (cal) | 30% | R50 18%, R34 6%, CNx-atto 2%, R18 2% | +0.4% | no |
| Baseline: ResNet8x2 + correctness head (BCE) | b90 | ene | 87.95 (+0.00) | pending (= fixed R101) | FB: fixed R101 | 0% | - | 0% | FB |
| Baseline: ResNet8x2 + correctness head (BCE) | b95 | lat | 87.95 (+0.00) | pending (= fixed R101) | FB: fixed R101 | 0% | - | 0% | FB |
| Baseline: ResNet8x2 + correctness head (BCE) | b95 | ene | 87.95 (+0.00) | pending (= fixed R101) | FB: fixed R101 | 0% | - | 0% | FB |
| A: handcrafted features + Taylor kNN chain (cited, not re-run) | 1 pp lower bound | lat/ene | 79.2-79.9 (-8.0 to -8.8) | not opened | - | mostly lcnet_075 (93%) | - | - | FB (all variants; saving would be 69-72% with free features) |
| B (new): ResNet8x2 features + Taylor kNN chain, paper pool | old | lat | 87.95 (+0.00) | pending (= fixed R101) | FB: fixed R101 | 0% | - | 0% | FB |
| B (new): ResNet8x2 features + Taylor kNN chain, paper pool | old | ene | 87.95 (+0.00) | pending (= fixed R101) | FB: fixed R101 | 0% | - | 0% | FB |
| B (new): ResNet8x2 features + Taylor kNN chain, paper pool | b90 | lat | 87.95 (+0.00) | pending (= fixed R101) | FB: fixed R101 | 0% | - | 0% | FB |
| B (new): ResNet8x2 features + Taylor kNN chain, paper pool | b90 | ene | 87.95 (+0.00) | pending (= fixed R101) | FB: fixed R101 | 0% | - | 0% | FB |
| B (new): ResNet8x2 features + Taylor kNN chain, paper pool | b95 | lat | 87.95 (+0.00) | pending (= fixed R101) | FB: fixed R101 | 0% | - | 0% | FB |
| B (new): ResNet8x2 features + Taylor kNN chain, paper pool | b95 | ene | 87.95 (+0.00) | pending (= fixed R101) | FB: fixed R101 | 0% | - | 0% | FB |
| B (new): ResNet8x2 features + Taylor kNN chain, all 12 | old | lat | 87.95 (+0.00) | pending (= fixed R101) | FB: fixed R101 | 0% | - | 0% | FB |
| B (new): ResNet8x2 features + Taylor kNN chain, all 12 | old | ene | 87.95 (+0.00) | pending (= fixed R101) | FB: fixed R101 | 0% | - | 0% | FB |
| B (new): ResNet8x2 features + Taylor kNN chain, all 12 | b90 | lat | 87.95 (+0.00) | pending (= fixed R101) | FB: fixed R101 | 0% | - | 0% | FB |
| B (new): ResNet8x2 features + Taylor kNN chain, all 12 | b90 | ene | 87.95 (+0.00) | pending (= fixed R101) | FB: fixed R101 | 0% | - | 0% | FB |
| B (new): ResNet8x2 features + Taylor kNN chain, all 12 | b95 | lat | 87.95 (+0.00) | pending (= fixed R101) | FB: fixed R101 | 0% | - | 0% | FB |
| B (new): ResNet8x2 features + Taylor kNN chain, all 12 | b95 | ene | 87.95 (+0.00) | pending (= fixed R101) | FB: fixed R101 | 0% | - | 0% | FB |
| C: ResNet8x2 + exact expected reward R1 (energy-normalised cost) [3/3 seeds routed] | old | lat | 87.10 (-0.85 [-1.85, +0.00]) | pending (HPC predictions) | -0.07 [-0.74, +0.59] (cal) | 62% | R50 62% | +14.2% | no |
| C: ResNet8x2 + exact expected reward R1 (energy-normalised cost) [3/3 seeds routed] | old | ene | 87.10 (-0.85 [-1.85, +0.00]) | pending (HPC predictions) | -0.07 [-0.74, +0.59] (cal) | 62% | R50 62% | +13.6% | no |
| C: ResNet8x2 + exact expected reward R1 (energy-normalised cost) [3/3 seeds routed] | b90 | lat | 87.60 (-0.35 [-1.25, +0.55]) | pending (HPC predictions) | +0.27 [-0.39, +0.91] (cal) | 49% | R50 49% | +8.3% | no |
| C: ResNet8x2 + exact expected reward R1 (energy-normalised cost) [3/3 seeds routed] | b90 | ene | 87.60 (-0.35 [-1.25, +0.55]) | pending (HPC predictions) | +0.27 [-0.39, +0.91] (cal) | 49% | R50 49% | +7.8% | no |
| C: ResNet8x2 + exact expected reward R1 (energy-normalised cost) [3/3 seeds routed] | b95 | lat | 87.90 (-0.05 [-0.90, +0.80]) | pending (HPC predictions) | +0.55 [-0.07, +1.18] (cal) | 48% | R50 48% | +7.7% | no |
| C: ResNet8x2 + exact expected reward R1 (energy-normalised cost) [3/3 seeds routed] | b95 | ene | 87.90 (-0.05 [-0.90, +0.80]) | pending (HPC predictions) | +0.55 [-0.07, +1.18] (cal) | 48% | R50 48% | +7.3% | no |
| C: ... reward R2 (BlockDrop style) | old | lat | 87.95 (+0.00) | pending (= fixed R101) | FB: fixed R101 | 0% | - | 0% | FB |
| C: ... reward R2 (BlockDrop style) | old | ene | 87.95 (+0.00) | pending (= fixed R101) | FB: fixed R101 | 0% | - | 0% | FB |
| C: ... reward R2 (BlockDrop style) | b90 | lat | 87.95 (+0.00) | pending (= fixed R101) | FB: fixed R101 | 0% | - | 0% | FB |
| C: ... reward R2 (BlockDrop style) | b90 | ene | 87.95 (+0.00) | pending (= fixed R101) | FB: fixed R101 | 0% | - | 0% | FB |
| C: ... reward R2 (BlockDrop style) | b95 | lat | 87.95 (+0.00) | pending (= fixed R101) | FB: fixed R101 | 0% | - | 0% | FB |
| C: ... reward R2 (BlockDrop style) | b95 | ene | 87.95 (+0.00) | pending (= fixed R101) | FB: fixed R101 | 0% | - | 0% | FB |
| D: C + Taylor complementarity pool, R1 [3/3 seeds routed] | old | lat | 87.05 (-0.90 [-1.90, +0.15]) | pending (HPC predictions) | -0.17 [-0.83, +0.43] (cal) | 58% | R50 58% | +12.3% | no |
| D: C + Taylor complementarity pool, R1 [3/3 seeds routed] | old | ene | 86.95 (-1.00 [-2.25, +0.15]) | pending (HPC predictions) | +0.01 [-0.48, +0.45] (cal) | 81% | R50 81% | +21.8% | no |
| D: C + Taylor complementarity pool, R1 [3/3 seeds routed] | b90 | lat | 87.75 (-0.20 [-1.15, +0.75]) | pending (HPC predictions) | +0.47 [-0.18, +1.16] (cal) | 54% | R50 54% | +10.4% | no |
| D: C + Taylor complementarity pool, R1 [3/3 seeds routed] | b90 | ene | 87.80 (-0.15 [-1.10, +0.75]) | pending (HPC predictions) | +0.56 [-0.10, +1.22] (cal) | 57% | R50 57% | +11.1% | no |
| D: C + Taylor complementarity pool, R1 [3/3 seeds routed] | b95 | lat | 87.75 (-0.20 [-1.15, +0.75]) | pending (HPC predictions) | +0.47 [-0.18, +1.16] (cal) | 54% | R50 54% | +10.4% | no |
| D: C + Taylor complementarity pool, R1 [3/3 seeds routed] | b95 | ene | 87.80 (-0.15 [-1.10, +0.75]) | pending (HPC predictions) | +0.56 [-0.10, +1.22] (cal) | 57% | R50 57% | +11.1% | no |
| D: ... R2 | old | lat | 87.95 (+0.00) | pending (= fixed R101) | FB: fixed R101 | 0% | - | 0% | FB |
| D: ... R2 | old | ene | 87.95 (+0.00) | pending (= fixed R101) | FB: fixed R101 | 0% | - | 0% | FB |
| D: ... R2 | b90 | lat | 87.95 (+0.00) | pending (= fixed R101) | FB: fixed R101 | 0% | - | 0% | FB |
| D: ... R2 | b90 | ene | 87.95 (+0.00) | pending (= fixed R101) | FB: fixed R101 | 0% | - | 0% | FB |
| D: ... R2 | b95 | lat | 87.95 (+0.00) | pending (= fixed R101) | FB: fixed R101 | 0% | - | 0% | FB |
| D: ... R2 | b95 | ene | 87.95 (+0.00) | pending (= fixed R101) | FB: fixed R101 | 0% | - | 0% | FB |
| F: hardware-aware reward (objective cost + router charge), 12 models, R1 [3/3 seeds routed] | old | lat | 87.20 (-0.75 [-1.75, +0.15]) | pending (HPC predictions) | +0.04 [-0.63, +0.65] (cal) | 63% | R50 63% | +14.7% | no |
| F: hardware-aware reward (objective cost + router charge), 12 models, R1 [3/3 seeds routed] | old | ene | 87.10 (-0.85 [-1.85, +0.00]) | pending (HPC predictions) | -0.07 [-0.74, +0.59] (cal) | 62% | R50 62% | +13.6% | no |
| F: hardware-aware reward (objective cost + router charge), 12 models, R1 [3/3 seeds routed] | b90 | lat | 87.55 (-0.40 [-1.30, +0.45]) | pending (HPC predictions) | +0.26 [-0.40, +0.89] (cal) | 53% | R50 53% | +9.9% | no |
| F: hardware-aware reward (objective cost + router charge), 12 models, R1 [3/3 seeds routed] | b90 | ene | 87.60 (-0.35 [-1.25, +0.55]) | pending (HPC predictions) | +0.27 [-0.39, +0.91] (cal) | 49% | R50 49% | +7.8% | no |
| F: hardware-aware reward (objective cost + router charge), 12 models, R1 [3/3 seeds routed] | b95 | lat | 87.65 (-0.30 [-1.10, +0.50]) | pending (HPC predictions) | +0.27 [-0.33, +0.86] (cal) | 46% | R50 46% | +6.7% | no |
| F: hardware-aware reward (objective cost + router charge), 12 models, R1 [3/3 seeds routed] | b95 | ene | 87.90 (-0.05 [-0.90, +0.80]) | pending (HPC predictions) | +0.55 [-0.07, +1.18] (cal) | 48% | R50 48% | +7.3% | no |
| F: ... R2 | old | lat | 87.95 (+0.00) | pending (= fixed R101) | FB: fixed R101 | 0% | - | 0% | FB |
| F: ... R2 | old | ene | 87.95 (+0.00) | pending (= fixed R101) | FB: fixed R101 | 0% | - | 0% | FB |
| F: ... R2 | b90 | lat | 87.95 (+0.00) | pending (= fixed R101) | FB: fixed R101 | 0% | - | 0% | FB |
| F: ... R2 | b90 | ene | 87.95 (+0.00) | pending (= fixed R101) | FB: fixed R101 | 0% | - | 0% | FB |
| F: ... R2 | b95 | lat | 87.95 (+0.00) | pending (= fixed R101) | FB: fixed R101 | 0% | - | 0% | FB |
| F: ... R2 | b95 | ene | 87.95 (+0.00) | pending (= fixed R101) | FB: fixed R101 | 0% | - | 0% | FB |

Row A is cited from `taylor_premodel/bank12_v1/SUMMARY.md` (same bank12 dev logits, same A40 trt_fp16 costs, same val+3k fit and 2k calibration split, but one fixed policy per variant and the 95% lower-bound rule; every variant failed the budget by about 8 pp and fell back). It was not re-run here because its conditions already match; its test set was never opened.
Row B: Taylor's chain on the ResNet8x2 features (129-d, min-max scaled with the fit min/max, K = 5 Euclidean, >= 3 votes, chain in Algorithm-1 order, fallback ResNet101, one policy per objective, no knob). The kNN query itself is not in the A40 charge above; measured on this PC it costs 1.5 ms per image (CPU, brute force, 8k x 129), several times the 0.89 ms ResNet101 call; a deployed version would need a much cheaper index.
Rows C vs F: at B1 the router charge is a constant offset of the cost, so R1 gives the same policy for C and F up to (a) C trains on energy only and is locked under both objectives, F trains on the objective being locked; (b) in R2 the offset enters the square. Row E (batch aggregation) is in its own section.

## Same variants, 9-model PC-cost bank vs bank12 (A40 costs)

9-model columns are the earlier run (test 10k follow-up: 'beat' = routed, lift over random mix CI above 0, saving above 0, test gap >= -1 pp). Bank12 columns are on CALIBRATION unless test rows exist ('beat' = routed, calibration lift CI above 0, saving above 0), so they are not directly comparable to the 9-model test counts until the bank12 test predictions are in.

| variant | lock | 9-model locks | 9-model routed | 9-model beat (test) | 9-model mean saving of beats | bank12 locks | bank12 routed | bank12 beat | bank12 mean saving of beats | bank12 cal gap < -1 pp (routed) |
|---|---|---|---|---|---|---|---|---|---|---|
| bin | b90 | 12 | 2 | 2 | +5.7% | 12 | 5 | 0 | - | 0 |
| bin | b90+shrink | 12 | 4 | 2 | +8.6% | 12 | 8 | 4 | +5.7% | 0 |
| bin | b95 | 12 | 2 | 2 | +2.2% | 12 | 3 | 0 | - | 0 |
| bin | b95+shrink | 12 | 2 | 1 | +4.1% | 12 | 4 | 1 | +7.6% | 0 |
| bin | old | 12 | 7 | 1 | +4.2% | 12 | 11 | 6 | +25.1% | 0 |
| bin | old+shrink | 12 | 9 | 0 | - | 12 | 10 | 5 | +17.4% | 0 |
| knn10 | b90 | 12 | 3 | 3 | +15.2% | 12 | 7 | 2 | +4.3% | 0 |
| knn10 | b90+shrink | 12 | 2 | 2 | +16.7% | 12 | 7 | 2 | +6.4% | 0 |
| knn10 | b95 | 12 | 1 | 1 | +14.9% | 12 | 4 | 1 | +0.9% | 0 |
| knn10 | b95+shrink | 12 | 1 | 0 | - | 12 | 4 | 2 | +0.1% | 0 |
| knn10 | old | 12 | 8 | 0 | - | 12 | 12 | 6 | +22.7% | 0 |
| knn10 | old+shrink | 12 | 8 | 0 | - | 12 | 12 | 6 | +22.2% | 0 |
| knn30 | b90 | 12 | 3 | 2 | +9.4% | 12 | 11 | 2 | +0.3% | 0 |
| knn30 | b90+shrink | 12 | 2 | 1 | +11.8% | 12 | 7 | 0 | - | 0 |
| knn30 | b95 | 12 | 2 | 2 | +9.5% | 12 | 9 | 2 | +0.3% | 0 |
| knn30 | b95+shrink | 12 | 2 | 2 | +7.6% | 12 | 6 | 0 | - | 0 |
| knn30 | old | 12 | 9 | 0 | - | 12 | 12 | 6 | +22.2% | 0 |
| knn30 | old+shrink | 12 | 9 | 1 | +4.6% | 12 | 12 | 6 | +23.9% | 0 |
| lmargin | b90 | 12 | 3 | 2 | +10.8% | 12 | 1 | 1 | +15.6% | 0 |
| lmargin | b90+shrink | 12 | 3 | 2 | +10.1% | 12 | 4 | 4 | +4.6% | 0 |
| lmargin | b95 | 12 | 3 | 3 | +9.1% | 12 | 0 | 0 | - | 0 |
| lmargin | b95+shrink | 12 | 3 | 3 | +4.1% | 12 | 3 | 3 | +3.3% | 0 |
| lmargin | old | 12 | 5 | 0 | - | 12 | 10 | 8 | +14.1% | 0 |
| lmargin | old+shrink | 12 | 5 | 0 | - | 12 | 6 | 6 | +14.0% | 0 |
| pol-factor-exact | old | 12 | 4 | 1 | +4.0% | 12 | 10 | 4 | +14.2% | 0 |
| pol-factor-reinforce | old | 12 | 3 | 2 | +15.2% | 12 | 11 | 3 | +27.9% | 0 |
| pol-factor-st | old | 12 | 4 | 0 | - | 12 | 7 | 0 | - | 0 |
| pol-plain-exact | old | 12 | 2 | 0 | - | 12 | 12 | 4 | +25.6% | 0 |
| pol-plain-reinforce | old | 12 | 3 | 0 | - | 12 | 12 | 0 | - | 0 |
| pol-plain-st | old | 12 | 2 | 1 | +7.6% | 12 | 12 | 1 | +19.9% | 0 |
| prob | b90 | 12 | 0 | 0 | - | 12 | 6 | 5 | +7.8% | 0 |
| prob | b90+shrink | 12 | 0 | 0 | - | 12 | 12 | 5 | +7.7% | 0 |
| prob | b95 | 12 | 0 | 0 | - | 12 | 4 | 4 | +6.7% | 0 |
| prob | b95+shrink | 12 | 0 | 0 | - | 12 | 10 | 5 | +7.7% | 0 |
| prob | old | 12 | 0 | 0 | - | 12 | 12 | 5 | +8.7% | 0 |
| prob | old+shrink | 12 | 1 | 0 | - | 12 | 12 | 8 | +19.8% | 0 |

## (b) Complementarity pools: 2 / 3 / 5 / 12 (fit on dev 8k only; reference always in the pool)

Pools: **g2** = resnet101, mobilevit_s; **c2** = resnet101, lcnet_075; **g3** = resnet101, mobilevit_s, resnet50; **c3** = resnet101, lcnet_075, resnet18; **g5** = resnet101, mobilevit_s, resnet50, resnet34, convnext_atto; **c5** = resnet101, lcnet_075, resnet18, mobilenetv3_large, resnet50; **taylor** = lcnet_075, resnet101, resnet50, mobilevit_s, resnet34. g = gain-greedy (max oracle-accuracy gain), c = cost-aware greedy (gain per normalised cost, mean of latency and energy ratio), taylor = Algorithm 1 (most-often-cheapest-correct first, then most errors fixed, stop below 0.5 pp; reference already selected).

Taylor steps (dev 8k): lcnet_075 79.84% (+79.84), resnet101 92.58% (+12.74), resnet50 94.54% (+1.96), mobilevit_s 95.55% (+1.01), resnet34 96.17% (+0.62).

Oracle accuracy (best model per image, needs the label: upper bound) vs pool size, reference first then gain-greedy:

| size | model added | dev 8k oracle acc | calibration 2k oracle acc |
|---|---|---|---|
| 1 | resnet101 | 89.45 | 87.95 |
| 2 | mobilevit_s | 93.15 | 91.95 |
| 3 | resnet50 | 94.86 | 94.00 |
| 4 | resnet34 | 95.70 | 95.15 |
| 5 | convnext_atto | 96.28 | 95.80 |
| 6 | mobilenetv3_large | 96.67 | 96.15 |
| 7 | efficientnet_b0 | 96.95 | 96.30 |
| 8 | mobilenetv3_small | 97.16 | 96.80 |
| 9 | resnet18 | 97.30 | 97.05 |
| 10 | convnext_femto | 97.44 | 97.15 |
| 11 | shufflenetv2_x1_0 | 97.56 | 97.35 |
| 12 | lcnet_075 | 97.59 | 97.45 |

Head size: the policy head is Linear(32, 12) for every pool (masked softmax), so the router's own cost does not change with the pool; a smaller pool only reduces how many engines must be resident / switched.

Results per pool (R1 exact reward, objective-matched cost F; seed-42 lock or best routed seed; 'n/3' = routed seeds):

| method | lock | obj | cal acc (gap [CI]) | test acc (gap [CI]) | lift over matched-share random mix [CI] | leave R101 | model shares | saving after router cost (A40) | fallback |
|---|---|---|---|---|---|---|---|---|---|
| pool full12 R1 [3/3] | old | lat | 87.20 (-0.75 [-1.75, +0.15]) | pending (HPC predictions) | +0.04 [-0.63, +0.65] (cal) | 63% | R50 63% | +14.7% | no |
| pool full12 R1 [3/3] | old | ene | 87.10 (-0.85 [-1.85, +0.00]) | pending (HPC predictions) | -0.07 [-0.74, +0.59] (cal) | 62% | R50 62% | +13.6% | no |
| pool full12 R1 [3/3] | b95 | lat | 87.65 (-0.30 [-1.10, +0.50]) | pending (HPC predictions) | +0.27 [-0.33, +0.86] (cal) | 46% | R50 46% | +6.7% | no |
| pool full12 R1 [3/3] | b95 | ene | 87.90 (-0.05 [-0.90, +0.80]) | pending (HPC predictions) | +0.55 [-0.07, +1.18] (cal) | 48% | R50 48% | +7.3% | no |
| pool full12 R2 [0/3] | old | lat | 87.95 (+0.00) | pending (= fixed R101) | FB: fixed R101 | 0% | - | 0% | FB |
| pool full12 R2 [0/3] | old | ene | 87.95 (+0.00) | pending (= fixed R101) | FB: fixed R101 | 0% | - | 0% | FB |
| pool full12 R2 [0/3] | b95 | lat | 87.95 (+0.00) | pending (= fixed R101) | FB: fixed R101 | 0% | - | 0% | FB |
| pool full12 R2 [0/3] | b95 | ene | 87.95 (+0.00) | pending (= fixed R101) | FB: fixed R101 | 0% | - | 0% | FB |
| pool full12 R1 REINFORCE+factor head [3/3] | old | lat | 87.10 (-0.85 [-2.05, +0.35]) | pending (HPC predictions) | +0.19 [-0.26, +0.65] (cal) | 84% | R50 84% | +23.9% | no |
| pool full12 R1 REINFORCE+factor head [3/3] | old | ene | 87.10 (-0.85 [-1.90, +0.25]) | pending (HPC predictions) | +0.00 [-0.65, +0.59] (cal) | 66% | R50 65% | +15.5% | no |
| pool full12 R1 REINFORCE+factor head [3/3] | b95 | lat | 87.75 (-0.20 [-1.10, +0.60]) | pending (HPC predictions) | +0.43 [-0.24, +1.00] (cal) | 50% | R50 50% | +8.9% | no |
| pool full12 R1 REINFORCE+factor head [0/3] | b95 | ene | 87.95 (+0.00) | pending (= fixed R101) | FB: fixed R101 | 0% | - | 0% | FB |
| pool g5 R1 [3/3] | old | lat | 87.30 (-0.65 [-1.60, +0.25]) | pending (HPC predictions) | +0.11 [-0.56, +0.75] (cal) | 61% | R50 61% | +13.5% | no |
| pool g5 R1 [3/3] | old | ene | 87.50 (-0.45 [-1.40, +0.45]) | pending (HPC predictions) | +0.35 [-0.28, +1.01] (cal) | 64% | R50 64% | +14.2% | no |
| pool g5 R1 [3/3] | b95 | lat | 87.65 (-0.30 [-1.10, +0.50]) | pending (HPC predictions) | +0.28 [-0.37, +0.89] (cal) | 46% | R50 46% | +7.0% | no |
| pool g5 R1 [3/3] | b95 | ene | 87.75 (-0.20 [-1.10, +0.65]) | pending (HPC predictions) | +0.50 [-0.15, +1.14] (cal) | 56% | R50 56% | +10.9% | no |
| pool g5 R2 [1/3] | old | lat | 87.15 (-0.80 [-1.90, +0.20]) | pending (HPC predictions) | +0.67 [-0.14, +1.44] (cal) | 55% | R50 38%, CNx-atto 15%, R34 1% | +11.7% | no |
| pool g5 R2 [0/3] | old | ene | 87.95 (+0.00) | pending (= fixed R101) | FB: fixed R101 | 0% | - | 0% | FB |
| pool g5 R2 [0/3] | b95 | lat | 87.95 (+0.00) | pending (= fixed R101) | FB: fixed R101 | 0% | - | 0% | FB |
| pool g5 R2 [0/3] | b95 | ene | 87.95 (+0.00) | pending (= fixed R101) | FB: fixed R101 | 0% | - | 0% | FB |
| pool g5 R1 REINFORCE+factor head [3/3] | old | lat | 87.05 (-0.90 [-2.25, +0.35]) | pending (HPC predictions) | +0.27 [-0.04, +0.62] (cal) | 94% | R50 94% | +28.5% | no |
| pool g5 R1 REINFORCE+factor head [3/3] | old | ene | 87.20 (-0.75 [-2.10, +0.45]) | pending (HPC predictions) | +0.31 [-0.17, +0.78] (cal) | 84% | R50 83% | +23.1% | no |
| pool g5 R1 REINFORCE+factor head [2/3] | b95 | lat | 87.90 (-0.05 [-1.20, +1.00]) | pending (HPC predictions) | +1.02 [+0.27, +1.84] (cal) | 69% | R50 48%, R34 20% | +17.5% | no |
| pool g5 R1 REINFORCE+factor head [2/3] | b95 | ene | 87.85 (-0.10 [-1.00, +0.70]) | pending (HPC predictions) | +0.59 [-0.14, +1.31] (cal) | 46% | R50 39%, MViT-S 7% | +6.3% | no |
| pool c5 R1 [3/3] | old | lat | 87.60 (-0.35 [-1.30, +0.55]) | pending (HPC predictions) | +0.35 [-0.30, +0.97] (cal) | 56% | R50 56% | +11.4% | no |
| pool c5 R1 [3/3] | old | ene | 87.65 (-0.30 [-1.25, +0.55]) | pending (HPC predictions) | +0.39 [-0.28, +0.99] (cal) | 55% | R50 55% | +10.3% | no |
| pool c5 R1 [3/3] | b95 | lat | 87.90 (-0.05 [-0.90, +0.70]) | pending (HPC predictions) | +0.48 [-0.18, +1.14] (cal) | 42% | R50 42% | +5.1% | no |
| pool c5 R1 [3/3] | b95 | ene | 87.90 (-0.05 [-0.90, +0.70]) | pending (HPC predictions) | +0.47 [-0.18, +1.13] (cal) | 42% | R50 42% | +4.5% | no |
| pool c5 R2 [0/3] | old | lat | 87.95 (+0.00) | pending (= fixed R101) | FB: fixed R101 | 0% | - | 0% | FB |
| pool c5 R2 [0/3] | old | ene | 87.95 (+0.00) | pending (= fixed R101) | FB: fixed R101 | 0% | - | 0% | FB |
| pool c5 R2 [0/3] | b95 | lat | 87.95 (+0.00) | pending (= fixed R101) | FB: fixed R101 | 0% | - | 0% | FB |
| pool c5 R2 [0/3] | b95 | ene | 87.95 (+0.00) | pending (= fixed R101) | FB: fixed R101 | 0% | - | 0% | FB |
| pool c5 R1 REINFORCE+factor head [3/3] | old | lat | 87.00 (-0.95 [-2.10, +0.05]) | pending (HPC predictions) | +0.40 [-0.32, +1.08] (cal) | 73% | R50 61%, R18 12% | +22.0% | no |
| pool c5 R1 REINFORCE+factor head [3/3] | old | ene | 87.20 (-0.75 [-1.90, +0.30]) | pending (HPC predictions) | +0.21 [-0.34, +0.76] (cal) | 77% | R50 77% | +20.2% | no |
| pool c5 R1 REINFORCE+factor head [3/3] | b95 | lat | 87.55 (-0.40 [-1.10, +0.25]) | pending (HPC predictions) | +0.04 [-0.61, +0.64] (cal) | 35% | R50 35% | +1.9% | no |
| pool c5 R1 REINFORCE+factor head [3/3] | b95 | ene | 87.55 (-0.40 [-1.10, +0.25]) | pending (HPC predictions) | +0.08 [-0.52, +0.65] (cal) | 33% | R50 32%, R18 2% | +1.2% | no |
| pool taylor R1 [3/3] | old | lat | 87.05 (-0.90 [-1.90, +0.15]) | pending (HPC predictions) | -0.17 [-0.83, +0.43] (cal) | 58% | R50 58% | +12.3% | no |
| pool taylor R1 [3/3] | old | ene | 86.95 (-1.00 [-2.25, +0.15]) | pending (HPC predictions) | +0.01 [-0.48, +0.45] (cal) | 81% | R50 81% | +21.8% | no |
| pool taylor R1 [3/3] | b95 | lat | 87.75 (-0.20 [-1.15, +0.75]) | pending (HPC predictions) | +0.47 [-0.18, +1.16] (cal) | 54% | R50 54% | +10.4% | no |
| pool taylor R1 [3/3] | b95 | ene | 87.80 (-0.15 [-1.10, +0.75]) | pending (HPC predictions) | +0.56 [-0.10, +1.22] (cal) | 57% | R50 57% | +11.1% | no |
| pool taylor R2 [0/3] | old | lat | 87.95 (+0.00) | pending (= fixed R101) | FB: fixed R101 | 0% | - | 0% | FB |
| pool taylor R2 [0/3] | old | ene | 87.95 (+0.00) | pending (= fixed R101) | FB: fixed R101 | 0% | - | 0% | FB |
| pool taylor R2 [0/3] | b95 | lat | 87.95 (+0.00) | pending (= fixed R101) | FB: fixed R101 | 0% | - | 0% | FB |
| pool taylor R2 [0/3] | b95 | ene | 87.95 (+0.00) | pending (= fixed R101) | FB: fixed R101 | 0% | - | 0% | FB |
| pool taylor R1 REINFORCE+factor head [3/3] | old | lat | 87.75 (-0.20 [-1.15, +0.65]) | pending (HPC predictions) | +0.51 [-0.17, +1.12] (cal) | 56% | R50 56% | +11.6% | no |
| pool taylor R1 REINFORCE+factor head [3/3] | old | ene | 87.00 (-0.95 [-2.35, +0.35]) | pending (HPC predictions) | +0.15 [-0.32, +0.67] (cal) | 86% | R50 83%, R34 2% | +24.1% | no |
| pool taylor R1 REINFORCE+factor head [1/3] | b95 | lat | 87.75 (-0.20 [-1.10, +0.70]) | pending (HPC predictions) | +0.53 [-0.18, +1.31] (cal) | 48% | R50 36%, R34 12% | +8.0% | no |
| pool taylor R1 REINFORCE+factor head [1/3] | b95 | ene | 87.80 (-0.15 [-1.00, +0.65]) | pending (HPC predictions) | +0.32 [-0.31, +0.96] (cal) | 37% | R50 37% | +2.6% | no |
| pool g3 R1 [3/3] | old | lat | 87.25 (-0.70 [-1.75, +0.30]) | pending (HPC predictions) | +0.12 [-0.56, +0.75] (cal) | 65% | R50 65% | +15.6% | no |
| pool g3 R1 [3/3] | old | ene | 87.05 (-0.90 [-2.20, +0.40]) | pending (HPC predictions) | +0.26 [-0.11, +0.64] (cal) | 93% | R50 93% | +27.0% | no |
| pool g3 R1 [3/3] | b95 | lat | 87.70 (-0.25 [-1.10, +0.60]) | pending (HPC predictions) | +0.31 [-0.34, +0.97] (cal) | 45% | R50 45% | +6.4% | no |
| pool g3 R1 [3/3] | b95 | ene | 87.65 (-0.30 [-1.15, +0.50]) | pending (HPC predictions) | +0.27 [-0.36, +0.89] (cal) | 46% | R50 46% | +6.3% | no |
| pool g3 R2 [0/3] | old | lat | 87.95 (+0.00) | pending (= fixed R101) | FB: fixed R101 | 0% | - | 0% | FB |
| pool g3 R2 [0/3] | old | ene | 87.95 (+0.00) | pending (= fixed R101) | FB: fixed R101 | 0% | - | 0% | FB |
| pool g3 R2 [0/3] | b95 | lat | 87.95 (+0.00) | pending (= fixed R101) | FB: fixed R101 | 0% | - | 0% | FB |
| pool g3 R2 [0/3] | b95 | ene | 87.95 (+0.00) | pending (= fixed R101) | FB: fixed R101 | 0% | - | 0% | FB |
| pool g3 R1 REINFORCE+factor head [3/3] | old | lat | 87.05 (-0.90 [-1.80, -0.10]) | pending (HPC predictions) | -0.26 [-0.94, +0.38] (cal) | 51% | R50 51% | +9.2% | no |
| pool g3 R1 REINFORCE+factor head [3/3] | old | ene | 86.95 (-1.00 [-2.30, +0.35]) | pending (HPC predictions) | +0.32 [-0.08, +0.76] (cal) | 98% | R50 92%, MViT-S 6% | +29.4% | no |
| pool g3 R1 REINFORCE+factor head [3/3] | b95 | lat | 88.15 (+0.20 [-0.65, +1.05]) | pending (HPC predictions) | +0.83 [+0.09, +1.54] (cal) | 44% | R50 40%, MViT-S 5% | +5.4% | no |
| pool g3 R1 REINFORCE+factor head [3/3] | b95 | ene | 87.65 (-0.30 [-1.15, +0.45]) | pending (HPC predictions) | +0.30 [-0.36, +0.99] (cal) | 44% | R50 42%, MViT-S 2% | +5.7% | no |
| pool c3 R1 [2/3] | old | lat | 87.05 (-0.90 [-1.80, -0.00]) | pending (HPC predictions) | +1.49 [+0.75, +2.25] (cal) | 49% | R18 49% | +19.8% | no |
| pool c3 R1 [2/3] | old | ene | 86.95 (-1.00 [-1.90, -0.15]) | pending (HPC predictions) | +1.52 [+0.81, +2.27] (cal) | 52% | R18 52% | +22.4% | no |
| pool c3 R1 [2/3] | b95 | lat | 87.55 (-0.40 [-1.10, +0.30]) | pending (HPC predictions) | +1.27 [+0.63, +1.97] (cal) | 34% | R18 34% | +9.6% | no |
| pool c3 R1 [2/3] | b95 | ene | 87.75 (-0.20 [-0.65, +0.30]) | pending (HPC predictions) | +0.92 [+0.44, +1.43] (cal) | 23% | R18 23% | +2.2% | no |
| pool c3 R2 [0/3] | old | lat | 87.95 (+0.00) | pending (= fixed R101) | FB: fixed R101 | 0% | - | 0% | FB |
| pool c3 R2 [0/3] | old | ene | 87.95 (+0.00) | pending (= fixed R101) | FB: fixed R101 | 0% | - | 0% | FB |
| pool c3 R2 [0/3] | b95 | lat | 87.95 (+0.00) | pending (= fixed R101) | FB: fixed R101 | 0% | - | 0% | FB |
| pool c3 R2 [0/3] | b95 | ene | 87.95 (+0.00) | pending (= fixed R101) | FB: fixed R101 | 0% | - | 0% | FB |
| pool c3 R1 REINFORCE+factor head [2/3] | old | lat | 87.40 (-0.55 [-1.30, +0.20]) | pending (HPC predictions) | +1.65 [+0.96, +2.35] (cal) | 45% | R18 45% | +17.1% | no |
| pool c3 R1 REINFORCE+factor head [2/3] | old | ene | 87.00 (-0.95 [-1.85, -0.10]) | pending (HPC predictions) | +1.53 [+0.79, +2.28] (cal) | 51% | R18 51% | +21.8% | no |
| pool c3 R1 REINFORCE+factor head [2/3] | b95 | lat | 87.60 (-0.35 [-1.00, +0.40]) | pending (HPC predictions) | +1.21 [+0.60, +1.86] (cal) | 32% | R18 32% | +8.1% | no |
| pool c3 R1 REINFORCE+factor head [1/3] | b95 | ene | 87.80 (-0.15 [-0.65, +0.35]) | pending (HPC predictions) | +0.88 [+0.37, +1.40] (cal) | 21% | R18 21% | +0.9% | no |
| pool g2 R1 [1/3] | old | lat | 86.95 (-1.00 [-1.90, -0.05]) | pending (HPC predictions) | +0.74 [+0.07, +1.55] (cal) | 59% | MViT-S 59% | +3.5% | no |
| pool g2 R1 [1/3] | old | ene | 87.05 (-0.90 [-1.85, +0.05]) | pending (HPC predictions) | +0.70 [-0.01, +1.49] (cal) | 54% | MViT-S 54% | +10.0% | no |
| pool g2 R1 [0/3] | b95 | lat | 87.95 (+0.00) | pending (= fixed R101) | FB: fixed R101 | 0% | - | 0% | FB |
| pool g2 R1 [0/3] | b95 | ene | 87.95 (+0.00) | pending (= fixed R101) | FB: fixed R101 | 0% | - | 0% | FB |
| pool g2 R2 [0/3] | old | lat | 87.95 (+0.00) | pending (= fixed R101) | FB: fixed R101 | 0% | - | 0% | FB |
| pool g2 R2 [0/3] | old | ene | 87.95 (+0.00) | pending (= fixed R101) | FB: fixed R101 | 0% | - | 0% | FB |
| pool g2 R2 [0/3] | b95 | lat | 87.95 (+0.00) | pending (= fixed R101) | FB: fixed R101 | 0% | - | 0% | FB |
| pool g2 R2 [0/3] | b95 | ene | 87.95 (+0.00) | pending (= fixed R101) | FB: fixed R101 | 0% | - | 0% | FB |
| pool g2 R1 REINFORCE+factor head [1/3] | old | lat | 87.00 (-0.95 [-1.90, +0.05]) | pending (HPC predictions) | +0.77 [+0.07, +1.55] (cal) | 58% | MViT-S 58% | +3.3% | no |
| pool g2 R1 REINFORCE+factor head [2/3] | old | ene | 86.95 (-1.00 [-1.75, -0.20]) | pending (HPC predictions) | +0.24 [-0.46, +0.91] (cal) | 42% | MViT-S 42% | +4.7% | no |
| pool g2 R1 REINFORCE+factor head [0/3] | b95 | lat | 87.95 (+0.00) | pending (= fixed R101) | FB: fixed R101 | 0% | - | 0% | FB |
| pool g2 R1 REINFORCE+factor head [0/3] | b95 | ene | 87.95 (+0.00) | pending (= fixed R101) | FB: fixed R101 | 0% | - | 0% | FB |
| pool c2 R1 [0/3] | old | lat | 87.95 (+0.00) | pending (= fixed R101) | FB: fixed R101 | 0% | - | 0% | FB |
| pool c2 R1 [1/3] | old | ene | 87.10 (-0.85 [-1.55, -0.20]) | pending (HPC predictions) | +1.74 [+1.08, +2.40] (cal) | 29% | LCNet 29% | +10.0% | no |
| pool c2 R1 [0/3] | b95 | lat | 87.95 (+0.00) | pending (= fixed R101) | FB: fixed R101 | 0% | - | 0% | FB |
| pool c2 R1 [1/3] | b95 | ene | 87.50 (-0.45 [-1.00, +0.10]) | pending (HPC predictions) | +1.78 [+1.18, +2.36] (cal) | 25% | LCNet 25% | +6.7% | no |
| pool c2 R2 [0/3] | old | lat | 87.95 (+0.00) | pending (= fixed R101) | FB: fixed R101 | 0% | - | 0% | FB |
| pool c2 R2 [0/3] | old | ene | 87.95 (+0.00) | pending (= fixed R101) | FB: fixed R101 | 0% | - | 0% | FB |
| pool c2 R2 [0/3] | b95 | lat | 87.95 (+0.00) | pending (= fixed R101) | FB: fixed R101 | 0% | - | 0% | FB |
| pool c2 R2 [0/3] | b95 | ene | 87.95 (+0.00) | pending (= fixed R101) | FB: fixed R101 | 0% | - | 0% | FB |
| pool c2 R1 REINFORCE+factor head [1/3] | old | lat | 86.95 (-1.00 [-1.65, -0.45]) | pending (HPC predictions) | +1.12 [+0.48, +1.67] (cal) | 24% | LCNet 24% | +3.7% | no |
| pool c2 R1 REINFORCE+factor head [1/3] | old | ene | 87.00 (-0.95 [-1.55, -0.40]) | pending (HPC predictions) | +0.63 [+0.06, +1.15] (cal) | 18% | LCNet 18% | +0.6% | no |
| pool c2 R1 REINFORCE+factor head [0/3] | b95 | lat | 87.95 (+0.00) | pending (= fixed R101) | FB: fixed R101 | 0% | - | 0% | FB |
| pool c2 R1 REINFORCE+factor head [0/3] | b95 | ene | 87.95 (+0.00) | pending (= fixed R101) | FB: fixed R101 | 0% | - | 0% | FB |

## (E) Batch aggregation of the per-image policy (Taylor pool, R1 exact, B32 / B64)

'batch' = mean of the per-image probabilities then ONE model for the whole request; 'sub' = per-image decisions with per-model sub-batches. Costs from the A40 pipeline table at the request size; router charge 14% of fixed-R101 at that size (assumed to scale); sub-batch costs interpolated. Seed 42 (or best routed seed). Deep Sets aggregation is in the HPC jobs, not run here.

| B | obj | lock | mode | fallback | cal acc | cal gap | lift (cal) | leave | saving | test acc / gap [CI] | test lift [CI] | test saving |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 32 | lat | old | batch | no | 87.23 | -0.72 | +0.12 | 66% | +11.3% | pending | pending | pending |
| 32 | lat | old | sub | FB (best fixed in budget: R101, saving +0.0%) | - | - | - | - | - | - | - | - |
| 32 | lat | b95 | batch | no | 87.23 | -0.72 | +0.12 | 66% | +11.3% | pending | pending | pending |
| 32 | lat | b95 | sub | FB (best fixed in budget: R101, saving +0.0%) | - | - | - | - | - | - | - | - |
| 32 | ene | old | batch | no | 86.98 | -0.97 | +0.05 | 81% | +16.8% | pending | pending | pending |
| 32 | ene | old | sub | no | 87.21 | -0.75 | +0.16 | 74% | +1.6% | pending | pending | pending |
| 32 | ene | b95 | batch | no | 87.24 | -0.72 | +0.14 | 68% | +11.8% | pending | pending | pending |
| 32 | ene | b95 | sub | no | 87.21 | -0.75 | +0.16 | 74% | +1.6% | pending | pending | pending |
| 64 | lat | old | batch | no | 87.21 | -0.74 | +0.13 | 70% | +12.2% | pending | pending | pending |
| 64 | lat | old | sub | no | 87.05 | -0.90 | -0.19 | 58% | +1.1% | pending | pending | pending |
| 64 | lat | b95 | batch | no | 87.21 | -0.74 | +0.13 | 70% | +12.2% | pending | pending | pending |
| 64 | lat | b95 | sub | no | 87.25 | -0.70 | +0.01 | 58% | +1.1% | pending | pending | pending |
| 64 | ene | old | batch | no | 86.97 | -0.98 | +0.11 | 88% | +18.6% | pending | pending | pending |
| 64 | ene | old | sub | no | 87.30 | -0.65 | +0.05 | 57% | +1.0% | pending | pending | pending |
| 64 | ene | b95 | batch | no | 87.17 | -0.78 | +0.11 | 71% | +12.5% | pending | pending | pending |
| 64 | ene | b95 | sub | no | 87.30 | -0.65 | +0.05 | 57% | +1.0% | pending | pending | pending |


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

## Appendix

Per-head calibration diagnostics (AUROC / Brier, not results) are in `work/fit_*_*.json` and are deliberately not summarised here.
