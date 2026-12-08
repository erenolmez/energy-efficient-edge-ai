# B1 literature routers: honest bottom line (read this first)

**Does anything beat the matched-share random mix at B1 after router cost? Technically yes, but weakly and not robustly.**

- Strict test (routed, lift-over-random-mix 95% image-bootstrap CI above 0, positive predicted saving with the A40-share router cost charged, test gap vs R101 >= -1 pp): **36 of 432 locks** (3 of 144 for seed 42, 14 for seed 43, 19 for seed 44; 33 on ResNet8x2 features, 3 on TinyCNN; 30 latency, 6 energy). 315 of 432 locks (73%) fell back to fixed R101. Mean saving of the 36: +9.1% (A40-share router charge; +26.8% on the direct-call cost basis), mean lift +1.9 pp over the random mix. Best cases: +15-22% predicted latency saving at 60-68% of images leaving R101 and test gap -0.5 to -0.9 pp.
- The random-mix lift alone is a weak criterion: at 60-80% share leaving R101 almost any difficulty-aware router has +1 to +2 pp over a random mix (difficulty-matched shuffle control adds about the same, +2.1 pp on average, so the routers are mostly sorting easy from hard images, which is real but is what any confidence signal does). It says nothing about whether the saving is large enough to matter.
- **Experiment 2 (conservative locking) is the clear effect.** With the old budget-edge lock 27 of 29 routed score-head locks miss the 1 pp budget on test (calibration gap about -0.9, test gap -1.3 to -2.4). With the lower-bootstrap-bound lock: 90% misses 2 of 11 routed locks, 95% misses 0 of 8 (shrinkage adds 0-1 misses). The price is that far fewer locks route at all (11 / 8 of 60 versus 29 of 60) and savings are smaller. Shrinkage toward the base rate did not help on its own.
- **Experiment 1 (soft targets):** neighbour-smoothed correctness (knn10) with the 90% bootstrap lock gave the largest in-budget savings (mean +15% over 3 beating locks, up to +22% predicted latency saving), versus +2-9% for the control (previous-style correctness head) with the same lock. lmargin is comparable to the control; true-class probability targets (prob) never routed (all 12 locks x rule fell back except one that missed budget). The knn gain is based on a handful of locks (ResNet8x2, latency, seeds 43/44, one of them seed 42 not at all), so I do not count it as established.
- **Experiment 3 (utility-trained policy):** REINFORCE with the factorised head gave 2 beating locks (about +15% saving, latency and energy, seed 44); exact-expectation, straight-through Gumbel and the plain head are mostly out of budget on test or fall back. The expected-utility objective did not find a better operating point than the thresholded correctness heads.
- **Energy** almost always fell back or missed budget (6 of the 36); the saving is latency-driven.
- **Seed instability:** the same variant with seed 42, 43 or 44 often locks differently (routed vs fallback, with test gaps differing by about 1 pp). The primary seed 42 has only 3 qualifying locks; seeds 43/44 have 14/19. Treat seed ranges as the honest uncertainty, not the image-bootstrap CI.

Comparison with the previous B1 router: the bin rows are the previous ResNet8x2 / TinyCNN correctness-head router re-run in this pipeline. The earlier wide32+rank router has no PC features (HPC only) and is not re-run here.

## Caveats and what was not done as specified
- **Soft targets earlier?** Searched pc_tests/ and the artifacts: true-class softmax probabilities were only used to build clusterings in error_cluster_oracle (soft-km-*) and cx_fusion weights; they were never used as router-head regression targets. kNN-smoothed correctness and log-prob-margin targets were not tried before.
- **A40 router cost:** /mnt/project-files/a40_b1_router/heldout_summary.md is not reachable from this machine. I charged 14% of fixed-R101 cost at B1 (from your brief) to both objectives for the lock; the PC-timed router first stage (similar ratio on latency, higher on energy) is reported for the locked policy. The A40 file was not opened.
- **Cost convention:** routers_v2 charges each routed image the router plus the cost table 'sub' call of the chosen model; at B1 the R101 sub call (32.7 ms / 939 mJ) is dearer than the fixed R101 first stage (25.1 ms / 661 mJ). Savings under this convention are conservative; the direct-call basis is in the detail table. Model costs are PC (RTX 2060), MobileViT-S estimated; these are cost-table predictions, not a measured serving loop.
- **Protocol:** heads fit on dev 8k with a 15% early-stopping holdout (single fit, as the earlier B1 routers; the 5-fold cross-fit on the same 8k was used only for the shrinkage slopes and the lambda grid of experiment 3, never calibration or test). Locks on calibration 2k, then test 10k as a follow-up (seen before). Seeds 42/43/44 re-run the whole pipeline. Frozen ResNet8x2 / TinyCNN-pre40k features, MLP trunk 128-32 + head; the wide32 backbone is HPC-only and not used.
- The EmbedLLM-style factorised head (rank-8 model embeddings dotted with the router embedding) is, up to rank and bias, a constrained linear head; the gain over the plain head, if any, comes from that rank constraint. The Gumbel/REINFORCE estimators are used as requested; the exact-expectation variant (no sampling needed with 9 models and full-information dev labels) is included as a reference.
- Conservative lock applied to experiment 3 was not done (spec limited it to the existing routers and experiment-1 heads).
- Random mix = same per-image model usage shuffled over images, no router cost (stronger on cost, weak on accuracy). Fixed R101 is the gap reference everywhere; fixed models competed in every lock (none within 1 pp except R101).

---

# B1 per-image routers from the literature (soft targets, conservative locking, utility-trained policy)

9-model bank (eight 128 px HPC checkpoints + MobileViT-S, ResNet101 reference / fallback), batch size 1, one model per image, all nine models eligible. PC cost model (RTX 2060 cost table, MobileViT-S costs estimated by the PC latency ratio). Frozen ResNet8x2 (128-d) / TinyCNN-pre40k (48-d) features; only an MLP trunk + head is trained. Routing granularity is open; the cascade is not a candidate here.

## Bottom line

- Locks: 432 (seed x backbone x head x lock rule x objective); 117 routed, 315 fell back to fixed R101 (73%). Fallbacks are reported as fallbacks, not as routing wins.
- A routed lock 'beats the random mix after router cost' only if the 95% image-bootstrap CI of its lift over the matched-share random mix is above 0 AND its predicted saving with the A40-share router cost is above 0 (the random mix itself is charged no router) AND its test gap vs R101 is >= -1 pp (point estimate): 36 of 117 routed locks (seed 42: 3 of 32).
  A further 77 routed locks have lift CI above 0 and positive saving but MISS the 1 pp budget on test (calibration lock did not replicate); they are not counted.

By variant (all seeds, backbones, objectives): locks / routed / beat (rule above) / mean saving A40 of the beats (latency-or-energy of the lock objective).

| variant | lock rule | locks | routed | test gap < -1 pp | beat | mean saving (beats) |
|---|---|---|---|---|---|---|
| bin (control = previous B1 router) | b90 | 12 | 2 | 0 | 2 | +5.7% |
| bin (control = previous B1 router) | b90+shrink | 12 | 4 | 1 | 2 | +8.6% |
| bin (control = previous B1 router) | b95 | 12 | 2 | 0 | 2 | +2.2% |
| bin (control = previous B1 router) | b95+shrink | 12 | 2 | 1 | 1 | +4.1% |
| bin (control = previous B1 router) | old | 12 | 7 | 6 | 1 | +4.2% |
| bin (control = previous B1 router) | old+shrink | 12 | 9 | 8 | 0 | - |
| knn10 (smoothed corr., k=10) | b90 | 12 | 3 | 0 | 3 | +15.2% |
| knn10 (smoothed corr., k=10) | b90+shrink | 12 | 2 | 0 | 2 | +16.7% |
| knn10 (smoothed corr., k=10) | b95 | 12 | 1 | 0 | 1 | +14.9% |
| knn10 (smoothed corr., k=10) | b95+shrink | 12 | 1 | 0 | 0 | - |
| knn10 (smoothed corr., k=10) | old | 12 | 8 | 7 | 0 | - |
| knn10 (smoothed corr., k=10) | old+shrink | 12 | 8 | 8 | 0 | - |
| knn30 (smoothed corr., k=30) | b90 | 12 | 3 | 1 | 2 | +9.4% |
| knn30 (smoothed corr., k=30) | b90+shrink | 12 | 2 | 1 | 1 | +11.8% |
| knn30 (smoothed corr., k=30) | b95 | 12 | 2 | 0 | 2 | +9.5% |
| knn30 (smoothed corr., k=30) | b95+shrink | 12 | 2 | 0 | 2 | +7.6% |
| knn30 (smoothed corr., k=30) | old | 12 | 9 | 9 | 0 | - |
| knn30 (smoothed corr., k=30) | old+shrink | 12 | 9 | 8 | 1 | +4.6% |
| lmargin (log-prob margin vs R101) | b90 | 12 | 3 | 1 | 2 | +10.8% |
| lmargin (log-prob margin vs R101) | b90+shrink | 12 | 3 | 1 | 2 | +10.1% |
| lmargin (log-prob margin vs R101) | b95 | 12 | 3 | 0 | 3 | +9.1% |
| lmargin (log-prob margin vs R101) | b95+shrink | 12 | 3 | 0 | 3 | +4.1% |
| lmargin (log-prob margin vs R101) | old | 12 | 5 | 5 | 0 | - |
| lmargin (log-prob margin vs R101) | old+shrink | 12 | 5 | 5 | 0 | - |
| policy exact / factor head | old | 12 | 4 | 3 | 1 | +4.0% |
| policy reinforce / factor head | old | 12 | 3 | 1 | 2 | +15.2% |
| policy st / factor head | old | 12 | 4 | 4 | 0 | - |
| policy exact / plain head | old | 12 | 2 | 2 | 0 | - |
| policy reinforce / plain head | old | 12 | 3 | 3 | 0 | - |
| policy st / plain head | old | 12 | 2 | 1 | 1 | +7.6% |
| prob (true-class prob.) | b90 | 12 | 0 | 0 | 0 | - |
| prob (true-class prob.) | b90+shrink | 12 | 0 | 0 | 0 | - |
| prob (true-class prob.) | b95 | 12 | 0 | 0 | 0 | - |
| prob (true-class prob.) | b95+shrink | 12 | 0 | 0 | 0 | - |
| prob (true-class prob.) | old | 12 | 0 | 0 | 0 | - |
| prob (true-class prob.) | old+shrink | 12 | 1 | 1 | 0 | - |
- Largest-saving locks that beat the random mix:

| seed | bb | variant | lock | obj | test gap [CI] | lift [CI] | leave R101 | saving (A40 router) |
|---|---|---|---|---|---|---|---|---|
| 43 | r8w2 | knn10 (smoothed corr., k=10) | b90 | lat | -0.84 [-1.40, -0.29] | +2.08 [+1.60, +2.54] | 67.8% | +21.9% |
| 44 | r8w2 | knn10 (smoothed corr., k=10) | b90 | lat | -0.51 [-1.03, +0.02] | +2.29 [+1.85, +2.77] | 63.6% | +19.5% |
| 44 | r8w2 | knn10 (smoothed corr., k=10) | b90+shrink | lat | -0.74 [-1.28, -0.18] | +2.06 [+1.60, +2.52] | 65.2% | +18.8% |
| 44 | r8w2 | knn30 (smoothed corr., k=30) | b90 | lat | -0.62 [-1.12, -0.10] | +2.10 [+1.61, +2.55] | 62.2% | +17.5% |
| 44 | r8w2 | lmargin (log-prob margin vs R101) | b90 | lat | -0.64 [-1.21, -0.11] | +2.14 [+1.69, +2.58] | 66.8% | +16.3% |

Cost caveat (applies to every saving below): the established routers_v2 convention charges the router at B1 plus the cost table's 'sub' call of the chosen model. For ResNet101 that call costs more than the fixed R101 first stage (32.7 vs 25.1 ms, 939 vs 661 mJ), so every image kept on R101 pays a penalty before any saving starts; 'direct-call' savings (chosen model's fixed first-stage cost + router) are in the detail table.

## Summary (seed-42 lock; 'seeds' = the three training seeds 42-44)

gap = accuracy minus fixed R101 (pp). cal = calibration 2k, test = test 10k follow-up (seen before), CI = 95% image bootstrap. lift = routed minus matched-share random mix (the same per-image model usage shuffled over images, no router cost), CI = image bootstrap; 'lift seeds' = min..max of the test lift over the routed seeds (n routed of 3), a seed range, not a CI. saving = predicted saving vs fixed R101 for the lock objective, router cost included (A40-share / PC-timed). FB = fell back to fixed R101 (the forced arm, i.e. the cheapest routed policy inside the budget, is shown in the detail).

### Experiment 1: soft-target heads (old budget-edge lock, no shrinkage)

| variant | bb | lock | obj | cal gap | cal lift | test gap [CI] | lift over random mix [CI] | lift seeds | leave R101 | model shares (non-R101) | saving A40 / PC | fallback |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| bin (control = previous B1 router) | r8w2 | old | ene | +0.00 | - | +0.00 [+0.00, +0.00] | FB (R101) | +1.75..+1.96 (2/3) | 0% | - | - | FB |
| bin (control = previous B1 router) | r8w2 | old | lat | -0.95 | +2.29 | -2.02 [-2.67, -1.35] | +1.32 [+0.86, +1.82] | +1.32..+1.90 (3/3) | 81.5% | R18 46%, R50 11%, MNv3-L 11%, R34 8%, MViT-S 4%, EffB0 1% | +31.2% / +30.9% | no |
| bin (control = previous B1 router) | tiny | old | ene | +0.00 | - | +0.00 [+0.00, +0.00] | FB (R101) | - (0/3) | 0% | - | - | FB |
| bin (control = previous B1 router) | tiny | old | lat | -0.75 | +1.32 | -1.29 [-1.87, -0.78] | +0.90 [+0.42, +1.33] | +0.90..+1.26 (2/3) | 54.9% | R18 23%, R34 12%, R50 7%, MNv3-L 7%, MViT-S 4%, EffB0 1% | +3.2% / +6.4% | no |
| knn10 (smoothed corr., k=10) | r8w2 | old | ene | -0.80 | +2.67 | -1.89 [-2.58, -1.26] | +1.62 [+1.15, +2.15] | +1.45..+1.73 (3/3) | 80.9% | R18 61%, MNv3-L 13%, MViT-S 3%, R50 2% | +22.2% / +16.8% | no |
| knn10 (smoothed corr., k=10) | r8w2 | old | lat | -0.70 | +2.79 | -2.08 [-2.78, -1.43] | +1.48 [+1.01, +2.00] | +1.36..+1.67 (3/3) | 80.9% | R18 61%, MNv3-L 7%, R34 5%, R50 4%, MViT-S 3% | +37.3% / +37.1% | no |
| knn10 (smoothed corr., k=10) | tiny | old | ene | +0.00 | - | +0.00 [+0.00, +0.00] | FB (R101) | - (0/3) | 0% | - | - | FB |
| knn10 (smoothed corr., k=10) | tiny | old | lat | +0.00 | - | +0.00 [+0.00, +0.00] | FB (R101) | +0.87..+1.06 (2/3) | 0% | - | - | FB |
| knn30 (smoothed corr., k=30) | r8w2 | old | ene | -1.00 | +2.06 | -1.47 [-2.08, -0.85] | +1.68 [+1.18, +2.15] | +1.60..+1.97 (3/3) | 73.7% | R18 54%, MNv3-L 13%, MViT-S 4%, R50 2% | +13.3% / +8.0% | no |
| knn30 (smoothed corr., k=30) | r8w2 | old | lat | -0.90 | +2.31 | -1.71 [-2.32, -1.09] | +1.60 [+1.13, +2.13] | +1.49..+1.93 (3/3) | 76.1% | R18 56%, MNv3-L 7%, R34 4%, MViT-S 4%, R50 3% | +31.5% / +31.2% | no |
| knn30 (smoothed corr., k=30) | tiny | old | ene | +0.00 | - | +0.00 [+0.00, +0.00] | FB (R101) | - (0/3) | 0% | - | - | FB |
| knn30 (smoothed corr., k=30) | tiny | old | lat | -0.55 | +1.64 | -1.26 [-1.81, -0.72] | +1.03 [+0.57, +1.48] | +1.00..+1.19 (3/3) | 57.5% | R18 30%, MNv3-L 9%, R50 7%, MViT-S 6%, R34 6% | +6.8% / +9.9% | no |
| lmargin (log-prob margin vs R101) | r8w2 | old | ene | +0.00 | - | +0.00 [+0.00, +0.00] | FB (R101) | +1.95..+2.12 (2/3) | 0% | - | - | FB |
| lmargin (log-prob margin vs R101) | r8w2 | old | lat | +0.15 | +2.88 | -1.33 [-1.97, -0.74] | +1.61 [+1.10, +2.09] | +1.61..+1.88 (3/3) | 73.0% | R18 33%, R34 16%, R50 9%, MViT-S 8%, MNv3-L 7% | +19.1% / +18.9% | no |
| lmargin (log-prob margin vs R101) | tiny | old | ene | +0.00 | - | +0.00 [+0.00, +0.00] | FB (R101) | - (0/3) | 0% | - | - | FB |
| lmargin (log-prob margin vs R101) | tiny | old | lat | +0.00 | - | +0.00 [+0.00, +0.00] | FB (R101) | - (0/3) | 0% | - | - | FB |
| prob (true-class prob.) | r8w2 | old | ene | +0.00 | - | +0.00 [+0.00, +0.00] | FB (R101) | - (0/3) | 0% | - | - | FB |
| prob (true-class prob.) | r8w2 | old | lat | +0.00 | - | +0.00 [+0.00, +0.00] | FB (R101) | - (0/3) | 0% | - | - | FB |
| prob (true-class prob.) | tiny | old | ene | +0.00 | - | +0.00 [+0.00, +0.00] | FB (R101) | - (0/3) | 0% | - | - | FB |
| prob (true-class prob.) | tiny | old | lat | +0.00 | - | +0.00 [+0.00, +0.00] | FB (R101) | - (0/3) | 0% | - | - | FB |

### Experiment 3: utility-trained policies (lambda grid from the cross-fit fold, old lock)

| variant | bb | lock | obj | cal gap | cal lift | test gap [CI] | lift over random mix [CI] | lift seeds | leave R101 | model shares (non-R101) | saving A40 / PC | fallback |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| policy exact / factor head | r8w2 | old | ene | -0.65 | +2.45 | -1.15 [-1.75, -0.61] | +1.86 [+1.40, +2.32] | +1.86..+1.86 (1/3) | 69.8% | R18 52%, R50 13%, MViT-S 4% | +15.2% / +9.8% | no |
| policy exact / factor head | r8w2 | old | lat | -0.50 | +2.63 | -1.36 [-1.96, -0.79] | +1.64 [+1.18, +2.10] | +1.64..+1.88 (2/3) | 73.9% | R18 44%, R50 20%, MNv3-L 10% | +26.6% / +26.4% | no |
| policy exact / factor head | tiny | old | ene | +0.00 | - | +0.00 [+0.00, +0.00] | FB (R101) | - (0/3) | 0% | - | - | FB |
| policy exact / factor head | tiny | old | lat | +0.00 | - | +0.00 [+0.00, +0.00] | FB (R101) | +1.20..+1.20 (1/3) | 0% | - | - | FB |
| policy reinforce / factor head | r8w2 | old | ene | +0.00 | - | +0.00 [+0.00, +0.00] | FB (R101) | +1.98..+1.98 (1/3) | 0% | - | - | FB |
| policy reinforce / factor head | r8w2 | old | lat | -0.85 | +2.11 | -1.21 [-1.78, -0.60] | +1.65 [+1.20, +2.12] | +1.65..+1.65 (2/3) | 67.8% | R18 46%, R50 17%, MNv3-L 5% | +23.5% / +23.3% | no |
| policy reinforce / factor head | tiny | old | ene | +0.00 | - | +0.00 [+0.00, +0.00] | FB (R101) | - (0/3) | 0% | - | - | FB |
| policy reinforce / factor head | tiny | old | lat | +0.00 | - | +0.00 [+0.00, +0.00] | FB (R101) | - (0/3) | 0% | - | - | FB |
| policy st / factor head | r8w2 | old | ene | -0.75 | +2.35 | -1.33 [-1.86, -0.78] | +1.76 [+1.33, +2.18] | +1.76..+1.93 (2/3) | 64.5% | R18 64% | +20.9% / +15.6% | no |
| policy st / factor head | r8w2 | old | lat | -0.35 | +2.71 | -1.50 [-2.10, -0.92] | +1.45 [+0.99, +1.89] | +1.45..+1.81 (2/3) | 72.3% | R18 43%, R50 21%, MNv3-L 8% | +25.4% / +25.2% | no |
| policy st / factor head | tiny | old | ene | +0.00 | - | +0.00 [+0.00, +0.00] | FB (R101) | - (0/3) | 0% | - | - | FB |
| policy st / factor head | tiny | old | lat | +0.00 | - | +0.00 [+0.00, +0.00] | FB (R101) | - (0/3) | 0% | - | - | FB |
| policy exact / plain head | r8w2 | old | ene | -0.35 | +2.80 | -1.41 [-1.93, -0.88] | +1.71 [+1.25, +2.12] | +1.71..+1.71 (1/3) | 65.1% | R18 65% | +21.7% / +16.3% | no |
| policy exact / plain head | r8w2 | old | lat | +0.00 | - | +0.00 [+0.00, +0.00] | FB (R101) | +1.53..+1.53 (1/3) | 0% | - | - | FB |
| policy exact / plain head | tiny | old | ene | +0.00 | - | +0.00 [+0.00, +0.00] | FB (R101) | - (0/3) | 0% | - | - | FB |
| policy exact / plain head | tiny | old | lat | +0.00 | - | +0.00 [+0.00, +0.00] | FB (R101) | - (0/3) | 0% | - | - | FB |
| policy reinforce / plain head | r8w2 | old | ene | -0.65 | +2.45 | -1.13 [-1.65, -0.59] | +1.92 [+1.49, +2.38] | +1.92..+1.92 (1/3) | 63.8% | R18 64% | +20.0% / +14.7% | no |
| policy reinforce / plain head | r8w2 | old | lat | +0.00 | - | +0.00 [+0.00, +0.00] | FB (R101) | +1.77..+1.77 (1/3) | 0% | - | - | FB |
| policy reinforce / plain head | tiny | old | ene | +0.00 | - | +0.00 [+0.00, +0.00] | FB (R101) | - (0/3) | 0% | - | - | FB |
| policy reinforce / plain head | tiny | old | lat | +0.00 | - | +0.00 [+0.00, +0.00] | FB (R101) | +1.04..+1.04 (1/3) | 0% | - | - | FB |
| policy st / plain head | r8w2 | old | ene | -0.90 | +2.45 | -1.87 [-2.45, -1.28] | +1.49 [+1.08, +1.87] | +1.49..+1.49 (1/3) | 70.2% | R18 70% | +27.9% / +22.5% | no |
| policy st / plain head | r8w2 | old | lat | +0.00 | - | +0.00 [+0.00, +0.00] | FB (R101) | - (0/3) | 0% | - | - | FB |
| policy st / plain head | tiny | old | ene | +0.00 | - | +0.00 [+0.00, +0.00] | FB (R101) | - (0/3) | 0% | - | - | FB |
| policy st / plain head | tiny | old | lat | +0.00 | - | +0.00 [+0.00, +0.00] | FB (R101) | +1.34..+1.34 (1/3) | 0% | - | - | FB |

### Experiment 2: conservative locks and shrinkage, all heads

| variant | bb | lock | obj | cal gap | cal lift | test gap [CI] | lift over random mix [CI] | lift seeds | leave R101 | model shares (non-R101) | saving A40 / PC | fallback |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| bin (control = previous B1 router) | r8w2 | b90 | ene | +0.00 | - | +0.00 [+0.00, +0.00] | FB (R101) | - (0/3) | 0% | - | - | FB |
| bin (control = previous B1 router) | r8w2 | b90 | lat | +0.00 | - | +0.00 [+0.00, +0.00] | FB (R101) | +1.46..+2.09 (2/3) | 0% | - | - | FB |
| bin (control = previous B1 router) | r8w2 | b90+shrink | ene | +0.00 | - | +0.00 [+0.00, +0.00] | FB (R101) | +2.04..+2.04 (1/3) | 0% | - | - | FB |
| bin (control = previous B1 router) | r8w2 | b90+shrink | lat | -0.10 | +2.19 | -0.28 [-0.77, +0.19] | +2.13 [+1.69, +2.57] | +1.91..+2.13 (2/3) | 61.2% | R18 30%, MNv3-L 10%, R50 9%, R34 6%, MViT-S 6% | +9.4% / +9.2% | no |
| bin (control = previous B1 router) | r8w2 | b95 | ene | +0.00 | - | +0.00 [+0.00, +0.00] | FB (R101) | - (0/3) | 0% | - | - | FB |
| bin (control = previous B1 router) | r8w2 | b95 | lat | +0.00 | - | +0.00 [+0.00, +0.00] | FB (R101) | +1.46..+1.94 (2/3) | 0% | - | - | FB |
| bin (control = previous B1 router) | r8w2 | b95+shrink | ene | +0.00 | - | +0.00 [+0.00, +0.00] | FB (R101) | +1.95..+1.95 (1/3) | 0% | - | - | FB |
| bin (control = previous B1 router) | r8w2 | b95+shrink | lat | +0.00 | - | +0.00 [+0.00, +0.00] | FB (R101) | +1.91..+1.91 (1/3) | 0% | - | - | FB |
| bin (control = previous B1 router) | r8w2 | old+shrink | ene | -0.55 | +2.58 | -1.67 [-2.29, -1.06] | +1.51 [+1.03, +2.01] | +1.51..+1.91 (3/3) | 76.9% | R18 48%, MNv3-L 16%, R50 6%, MViT-S 5% | +10.5% / +5.2% | no |
| bin (control = previous B1 router) | r8w2 | old+shrink | lat | -1.00 | +2.40 | -2.15 [-2.82, -1.50] | +1.33 [+0.81, +1.80] | +1.33..+1.50 (3/3) | 82.1% | R18 54%, R50 10%, MNv3-L 7%, R34 6%, MViT-S 4% | +35.1% / +34.9% | no |
| bin (control = previous B1 router) | tiny | b90 | ene | +0.00 | - | +0.00 [+0.00, +0.00] | FB (R101) | - (0/3) | 0% | - | - | FB |
| bin (control = previous B1 router) | tiny | b90 | lat | +0.00 | - | +0.00 [+0.00, +0.00] | FB (R101) | - (0/3) | 0% | - | - | FB |
| bin (control = previous B1 router) | tiny | b90+shrink | ene | +0.00 | - | +0.00 [+0.00, +0.00] | FB (R101) | - (0/3) | 0% | - | - | FB |
| bin (control = previous B1 router) | tiny | b90+shrink | lat | +0.00 | - | +0.00 [+0.00, +0.00] | FB (R101) | +1.18..+1.18 (1/3) | 0% | - | - | FB |
| bin (control = previous B1 router) | tiny | b95 | ene | +0.00 | - | +0.00 [+0.00, +0.00] | FB (R101) | - (0/3) | 0% | - | - | FB |
| bin (control = previous B1 router) | tiny | b95 | lat | +0.00 | - | +0.00 [+0.00, +0.00] | FB (R101) | - (0/3) | 0% | - | - | FB |
| bin (control = previous B1 router) | tiny | b95+shrink | ene | +0.00 | - | +0.00 [+0.00, +0.00] | FB (R101) | - (0/3) | 0% | - | - | FB |
| bin (control = previous B1 router) | tiny | b95+shrink | lat | +0.00 | - | +0.00 [+0.00, +0.00] | FB (R101) | - (0/3) | 0% | - | - | FB |
| bin (control = previous B1 router) | tiny | old+shrink | ene | +0.00 | - | +0.00 [+0.00, +0.00] | FB (R101) | - (0/3) | 0% | - | - | FB |
| bin (control = previous B1 router) | tiny | old+shrink | lat | -0.95 | +1.16 | -1.26 [-1.81, -0.76] | +0.93 [+0.48, +1.35] | +0.85..+1.18 (3/3) | 54.9% | R18 27%, MNv3-L 9%, R34 8%, R50 7%, MViT-S 4% | +4.1% / +7.2% | no |
| knn10 (smoothed corr., k=10) | r8w2 | b90 | ene | +0.00 | - | +0.00 [+0.00, +0.00] | FB (R101) | +2.18..+2.18 (1/3) | 0% | - | - | FB |
| knn10 (smoothed corr., k=10) | r8w2 | b90 | lat | +0.00 | - | +0.00 [+0.00, +0.00] | FB (R101) | +2.08..+2.29 (2/3) | 0% | - | - | FB |
| knn10 (smoothed corr., k=10) | r8w2 | b90+shrink | ene | +0.00 | - | +0.00 [+0.00, +0.00] | FB (R101) | - (0/3) | 0% | - | - | FB |
| knn10 (smoothed corr., k=10) | r8w2 | b90+shrink | lat | +0.00 | - | +0.00 [+0.00, +0.00] | FB (R101) | +1.97..+2.06 (2/3) | 0% | - | - | FB |
| knn10 (smoothed corr., k=10) | r8w2 | b95 | ene | +0.00 | - | +0.00 [+0.00, +0.00] | FB (R101) | - (0/3) | 0% | - | - | FB |
| knn10 (smoothed corr., k=10) | r8w2 | b95 | lat | +0.00 | - | +0.00 [+0.00, +0.00] | FB (R101) | +2.16..+2.16 (1/3) | 0% | - | - | FB |
| knn10 (smoothed corr., k=10) | r8w2 | b95+shrink | ene | +0.00 | - | +0.00 [+0.00, +0.00] | FB (R101) | - (0/3) | 0% | - | - | FB |
| knn10 (smoothed corr., k=10) | r8w2 | b95+shrink | lat | +0.00 | - | +0.00 [+0.00, +0.00] | FB (R101) | +1.58..+1.58 (1/3) | 0% | - | - | FB |
| knn10 (smoothed corr., k=10) | r8w2 | old+shrink | ene | -0.95 | +2.50 | -1.82 [-2.52, -1.17] | +1.68 [+1.22, +2.17] | +1.68..+1.82 (3/3) | 81.6% | R18 60%, MNv3-L 15%, MViT-S 4%, R50 2% | +21.0% / +15.7% | no |
| knn10 (smoothed corr., k=10) | r8w2 | old+shrink | lat | -0.95 | +2.65 | -2.29 [-2.99, -1.62] | +1.38 [+0.90, +1.88] | +1.22..+1.66 (3/3) | 83.9% | R18 62%, MNv3-L 7%, R34 5%, R50 5%, MViT-S 4% | +39.7% / +39.5% | no |
| knn10 (smoothed corr., k=10) | tiny | b90 | ene | +0.00 | - | +0.00 [+0.00, +0.00] | FB (R101) | - (0/3) | 0% | - | - | FB |
| knn10 (smoothed corr., k=10) | tiny | b90 | lat | +0.00 | - | +0.00 [+0.00, +0.00] | FB (R101) | - (0/3) | 0% | - | - | FB |
| knn10 (smoothed corr., k=10) | tiny | b90+shrink | ene | +0.00 | - | +0.00 [+0.00, +0.00] | FB (R101) | - (0/3) | 0% | - | - | FB |
| knn10 (smoothed corr., k=10) | tiny | b90+shrink | lat | +0.00 | - | +0.00 [+0.00, +0.00] | FB (R101) | - (0/3) | 0% | - | - | FB |
| knn10 (smoothed corr., k=10) | tiny | b95 | ene | +0.00 | - | +0.00 [+0.00, +0.00] | FB (R101) | - (0/3) | 0% | - | - | FB |
| knn10 (smoothed corr., k=10) | tiny | b95 | lat | +0.00 | - | +0.00 [+0.00, +0.00] | FB (R101) | - (0/3) | 0% | - | - | FB |
| knn10 (smoothed corr., k=10) | tiny | b95+shrink | ene | +0.00 | - | +0.00 [+0.00, +0.00] | FB (R101) | - (0/3) | 0% | - | - | FB |
| knn10 (smoothed corr., k=10) | tiny | b95+shrink | lat | +0.00 | - | +0.00 [+0.00, +0.00] | FB (R101) | - (0/3) | 0% | - | - | FB |
| knn10 (smoothed corr., k=10) | tiny | old+shrink | ene | +0.00 | - | +0.00 [+0.00, +0.00] | FB (R101) | - (0/3) | 0% | - | - | FB |
| knn10 (smoothed corr., k=10) | tiny | old+shrink | lat | -0.95 | +1.03 | -1.06 [-1.54, -0.54] | +0.96 [+0.53, +1.41] | +0.88..+0.96 (2/3) | 51.3% | R18 27%, R50 8%, MNv3-L 7%, MViT-S 6%, R34 3% | +1.2% / +4.3% | no |
| knn30 (smoothed corr., k=30) | r8w2 | b90 | ene | +0.00 | - | +0.00 [+0.00, +0.00] | FB (R101) | +2.01..+2.01 (1/3) | 0% | - | - | FB |
| knn30 (smoothed corr., k=30) | r8w2 | b90 | lat | +0.00 | - | +0.00 [+0.00, +0.00] | FB (R101) | +1.76..+2.10 (2/3) | 0% | - | - | FB |
| knn30 (smoothed corr., k=30) | r8w2 | b90+shrink | ene | +0.00 | - | +0.00 [+0.00, +0.00] | FB (R101) | - (0/3) | 0% | - | - | FB |
| knn30 (smoothed corr., k=30) | r8w2 | b90+shrink | lat | +0.00 | - | +0.00 [+0.00, +0.00] | FB (R101) | +1.87..+2.07 (2/3) | 0% | - | - | FB |
| knn30 (smoothed corr., k=30) | r8w2 | b95 | ene | +0.00 | - | +0.00 [+0.00, +0.00] | FB (R101) | - (0/3) | 0% | - | - | FB |
| knn30 (smoothed corr., k=30) | r8w2 | b95 | lat | +0.00 | - | +0.00 [+0.00, +0.00] | FB (R101) | +1.95..+2.08 (2/3) | 0% | - | - | FB |
| knn30 (smoothed corr., k=30) | r8w2 | b95+shrink | ene | +0.00 | - | +0.00 [+0.00, +0.00] | FB (R101) | - (0/3) | 0% | - | - | FB |
| knn30 (smoothed corr., k=30) | r8w2 | b95+shrink | lat | +0.00 | - | +0.00 [+0.00, +0.00] | FB (R101) | +2.00..+2.04 (2/3) | 0% | - | - | FB |
| knn30 (smoothed corr., k=30) | r8w2 | old+shrink | ene | -0.55 | +2.45 | -1.27 [-1.90, -0.66] | +1.82 [+1.32, +2.30] | +1.56..+1.92 (3/3) | 73.3% | R18 52%, MNv3-L 15%, MViT-S 5%, R50 1% | +11.0% / +5.6% | no |
| knn30 (smoothed corr., k=30) | r8w2 | old+shrink | lat | -1.00 | +2.20 | -1.70 [-2.31, -1.06] | +1.59 [+1.09, +2.04] | +1.59..+1.77 (3/3) | 76.2% | R18 55%, MNv3-L 7%, R34 5%, MViT-S 5%, R50 4% | +30.7% / +30.5% | no |
| knn30 (smoothed corr., k=30) | tiny | b90 | ene | +0.00 | - | +0.00 [+0.00, +0.00] | FB (R101) | - (0/3) | 0% | - | - | FB |
| knn30 (smoothed corr., k=30) | tiny | b90 | lat | +0.00 | - | +0.00 [+0.00, +0.00] | FB (R101) | - (0/3) | 0% | - | - | FB |
| knn30 (smoothed corr., k=30) | tiny | b90+shrink | ene | +0.00 | - | +0.00 [+0.00, +0.00] | FB (R101) | - (0/3) | 0% | - | - | FB |
| knn30 (smoothed corr., k=30) | tiny | b90+shrink | lat | +0.00 | - | +0.00 [+0.00, +0.00] | FB (R101) | - (0/3) | 0% | - | - | FB |
| knn30 (smoothed corr., k=30) | tiny | b95 | ene | +0.00 | - | +0.00 [+0.00, +0.00] | FB (R101) | - (0/3) | 0% | - | - | FB |
| knn30 (smoothed corr., k=30) | tiny | b95 | lat | +0.00 | - | +0.00 [+0.00, +0.00] | FB (R101) | - (0/3) | 0% | - | - | FB |
| knn30 (smoothed corr., k=30) | tiny | b95+shrink | ene | +0.00 | - | +0.00 [+0.00, +0.00] | FB (R101) | - (0/3) | 0% | - | - | FB |
| knn30 (smoothed corr., k=30) | tiny | b95+shrink | lat | +0.00 | - | +0.00 [+0.00, +0.00] | FB (R101) | - (0/3) | 0% | - | - | FB |
| knn30 (smoothed corr., k=30) | tiny | old+shrink | ene | +0.00 | - | +0.00 [+0.00, +0.00] | FB (R101) | - (0/3) | 0% | - | - | FB |
| knn30 (smoothed corr., k=30) | tiny | old+shrink | lat | -0.90 | +1.11 | -1.37 [-1.89, -0.86] | +0.74 [+0.30, +1.19] | +0.74..+1.12 (3/3) | 54.5% | R18 26%, MNv3-L 10%, R50 8%, MViT-S 6%, R34 5% | +2.9% / +6.0% | no |
| lmargin (log-prob margin vs R101) | r8w2 | b90 | ene | +0.00 | - | +0.00 [+0.00, +0.00] | FB (R101) | - (0/3) | 0% | - | - | FB |
| lmargin (log-prob margin vs R101) | r8w2 | b90 | lat | +0.15 | +2.88 | -1.33 [-1.97, -0.74] | +1.61 [+1.10, +2.09] | +1.61..+2.14 (3/3) | 73.0% | R18 33%, R34 16%, R50 9%, MViT-S 8%, MNv3-L 7% | +19.1% / +18.9% | no |
| lmargin (log-prob margin vs R101) | r8w2 | b90+shrink | ene | +0.00 | - | +0.00 [+0.00, +0.00] | FB (R101) | - (0/3) | 0% | - | - | FB |
| lmargin (log-prob margin vs R101) | r8w2 | b90+shrink | lat | +0.15 | +2.88 | -1.33 [-1.97, -0.74] | +1.61 [+1.10, +2.09] | +1.61..+2.06 (3/3) | 73.0% | R18 33%, R34 16%, R50 9%, MViT-S 8%, MNv3-L 7% | +19.1% / +18.9% | no |
| lmargin (log-prob margin vs R101) | r8w2 | b95 | ene | +0.00 | - | +0.00 [+0.00, +0.00] | FB (R101) | - (0/3) | 0% | - | - | FB |
| lmargin (log-prob margin vs R101) | r8w2 | b95 | lat | +0.10 | +2.24 | -0.35 [-0.86, +0.15] | +2.03 [+1.60, +2.50] | +1.94..+2.14 (3/3) | 60.0% | R18 23%, R34 14%, R50 9%, MViT-S 8%, MNv3-L 5% | +5.7% / +5.5% | no |
| lmargin (log-prob margin vs R101) | r8w2 | b95+shrink | ene | +0.00 | - | +0.00 [+0.00, +0.00] | FB (R101) | - (0/3) | 0% | - | - | FB |
| lmargin (log-prob margin vs R101) | r8w2 | b95+shrink | lat | +0.10 | +2.24 | -0.35 [-0.86, +0.15] | +2.03 [+1.60, +2.50] | +1.94..+2.30 (3/3) | 60.0% | R18 23%, R34 14%, R50 9%, MViT-S 8%, MNv3-L 5% | +5.7% / +5.5% | no |
| lmargin (log-prob margin vs R101) | r8w2 | old+shrink | ene | +0.00 | - | +0.00 [+0.00, +0.00] | FB (R101) | +1.95..+2.03 (2/3) | 0% | - | - | FB |
| lmargin (log-prob margin vs R101) | r8w2 | old+shrink | lat | +0.15 | +2.88 | -1.33 [-1.97, -0.74] | +1.61 [+1.10, +2.09] | +1.61..+1.81 (3/3) | 73.0% | R18 33%, R34 16%, R50 9%, MViT-S 8%, MNv3-L 7% | +19.1% / +18.9% | no |
| lmargin (log-prob margin vs R101) | tiny | b90 | ene | +0.00 | - | +0.00 [+0.00, +0.00] | FB (R101) | - (0/3) | 0% | - | - | FB |
| lmargin (log-prob margin vs R101) | tiny | b90 | lat | +0.00 | - | +0.00 [+0.00, +0.00] | FB (R101) | - (0/3) | 0% | - | - | FB |
| lmargin (log-prob margin vs R101) | tiny | b90+shrink | ene | +0.00 | - | +0.00 [+0.00, +0.00] | FB (R101) | - (0/3) | 0% | - | - | FB |
| lmargin (log-prob margin vs R101) | tiny | b90+shrink | lat | +0.00 | - | +0.00 [+0.00, +0.00] | FB (R101) | - (0/3) | 0% | - | - | FB |
| lmargin (log-prob margin vs R101) | tiny | b95 | ene | +0.00 | - | +0.00 [+0.00, +0.00] | FB (R101) | - (0/3) | 0% | - | - | FB |
| lmargin (log-prob margin vs R101) | tiny | b95 | lat | +0.00 | - | +0.00 [+0.00, +0.00] | FB (R101) | - (0/3) | 0% | - | - | FB |
| lmargin (log-prob margin vs R101) | tiny | b95+shrink | ene | +0.00 | - | +0.00 [+0.00, +0.00] | FB (R101) | - (0/3) | 0% | - | - | FB |
| lmargin (log-prob margin vs R101) | tiny | b95+shrink | lat | +0.00 | - | +0.00 [+0.00, +0.00] | FB (R101) | - (0/3) | 0% | - | - | FB |
| lmargin (log-prob margin vs R101) | tiny | old+shrink | ene | +0.00 | - | +0.00 [+0.00, +0.00] | FB (R101) | - (0/3) | 0% | - | - | FB |
| lmargin (log-prob margin vs R101) | tiny | old+shrink | lat | +0.00 | - | +0.00 [+0.00, +0.00] | FB (R101) | - (0/3) | 0% | - | - | FB |
| prob (true-class prob.) | r8w2 | b90 | ene | +0.00 | - | +0.00 [+0.00, +0.00] | FB (R101) | - (0/3) | 0% | - | - | FB |
| prob (true-class prob.) | r8w2 | b90 | lat | +0.00 | - | +0.00 [+0.00, +0.00] | FB (R101) | - (0/3) | 0% | - | - | FB |
| prob (true-class prob.) | r8w2 | b90+shrink | ene | +0.00 | - | +0.00 [+0.00, +0.00] | FB (R101) | - (0/3) | 0% | - | - | FB |
| prob (true-class prob.) | r8w2 | b90+shrink | lat | +0.00 | - | +0.00 [+0.00, +0.00] | FB (R101) | - (0/3) | 0% | - | - | FB |
| prob (true-class prob.) | r8w2 | b95 | ene | +0.00 | - | +0.00 [+0.00, +0.00] | FB (R101) | - (0/3) | 0% | - | - | FB |
| prob (true-class prob.) | r8w2 | b95 | lat | +0.00 | - | +0.00 [+0.00, +0.00] | FB (R101) | - (0/3) | 0% | - | - | FB |
| prob (true-class prob.) | r8w2 | b95+shrink | ene | +0.00 | - | +0.00 [+0.00, +0.00] | FB (R101) | - (0/3) | 0% | - | - | FB |
| prob (true-class prob.) | r8w2 | b95+shrink | lat | +0.00 | - | +0.00 [+0.00, +0.00] | FB (R101) | - (0/3) | 0% | - | - | FB |
| prob (true-class prob.) | r8w2 | old+shrink | ene | +0.00 | - | +0.00 [+0.00, +0.00] | FB (R101) | - (0/3) | 0% | - | - | FB |
| prob (true-class prob.) | r8w2 | old+shrink | lat | -0.90 | +1.93 | -2.08 [-2.76, -1.46] | +1.21 [+0.70, +1.69] | +1.21..+1.21 (1/3) | 82.6% | R34 32%, R18 26%, R50 14%, MViT-S 7%, MNv3-L 2% | +24.5% / +24.3% | no |
| prob (true-class prob.) | tiny | b90 | ene | +0.00 | - | +0.00 [+0.00, +0.00] | FB (R101) | - (0/3) | 0% | - | - | FB |
| prob (true-class prob.) | tiny | b90 | lat | +0.00 | - | +0.00 [+0.00, +0.00] | FB (R101) | - (0/3) | 0% | - | - | FB |
| prob (true-class prob.) | tiny | b90+shrink | ene | +0.00 | - | +0.00 [+0.00, +0.00] | FB (R101) | - (0/3) | 0% | - | - | FB |
| prob (true-class prob.) | tiny | b90+shrink | lat | +0.00 | - | +0.00 [+0.00, +0.00] | FB (R101) | - (0/3) | 0% | - | - | FB |
| prob (true-class prob.) | tiny | b95 | ene | +0.00 | - | +0.00 [+0.00, +0.00] | FB (R101) | - (0/3) | 0% | - | - | FB |
| prob (true-class prob.) | tiny | b95 | lat | +0.00 | - | +0.00 [+0.00, +0.00] | FB (R101) | - (0/3) | 0% | - | - | FB |
| prob (true-class prob.) | tiny | b95+shrink | ene | +0.00 | - | +0.00 [+0.00, +0.00] | FB (R101) | - (0/3) | 0% | - | - | FB |
| prob (true-class prob.) | tiny | b95+shrink | lat | +0.00 | - | +0.00 [+0.00, +0.00] | FB (R101) | - (0/3) | 0% | - | - | FB |
| prob (true-class prob.) | tiny | old+shrink | ene | +0.00 | - | +0.00 [+0.00, +0.00] | FB (R101) | - (0/3) | 0% | - | - | FB |
| prob (true-class prob.) | tiny | old+shrink | lat | +0.00 | - | +0.00 [+0.00, +0.00] | FB (R101) | - (0/3) | 0% | - | - | FB |

## Experiment 2: does the calibration lift replicate on test?

Per head and lock rule, averaged over the routed seeds (n of 3 routed; fallback seeds excluded): calibration lift over the random mix vs test lift, calibration vs test gap, and how many routed seeds miss the 1 pp budget on test (point estimate). A lock that replicates has test lift close to calibration lift.

| bb | head | obj | lock | routed seeds | cal gap | test gap | cal lift | test lift | test gap < -1 pp | mean leave R101 | mean saving A40 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| r8w2 | bin | ene | b90 | 0/3 | all fell back | | | | | | |
| r8w2 | bin | ene | b90+shrink | 1/3 | -0.05 | -0.95 | +2.90 | +2.04 | 0/1 | 70.3% | +7.7% |
| r8w2 | bin | ene | b95 | 0/3 | all fell back | | | | | | |
| r8w2 | bin | ene | b95+shrink | 1/3 | +0.15 | -0.90 | +2.97 | +1.95 | 0/1 | 67.1% | +4.1% |
| r8w2 | bin | ene | old | 2/3 | -0.43 | -1.22 | +2.62 | +1.86 | 2/2 | 72.3% | +10.2% |
| r8w2 | bin | ene | old+shrink | 3/3 | -0.75 | -1.59 | +2.44 | +1.66 | 3/3 | 76.4% | +13.5% |
| r8w2 | bin | lat | b90 | 2/3 | -0.10 | -0.46 | +2.08 | +1.77 | 0/2 | 54.4% | +5.7% |
| r8w2 | bin | lat | b90+shrink | 2/3 | +0.07 | -0.69 | +2.69 | +2.02 | 1/2 | 65.7% | +16.8% |
| r8w2 | bin | lat | b95 | 2/3 | +0.12 | -0.38 | +2.16 | +1.70 | 0/2 | 51.0% | +2.2% |
| r8w2 | bin | lat | b95+shrink | 1/3 | +0.25 | -1.10 | +3.19 | +1.91 | 1/1 | 70.3% | +24.2% |
| r8w2 | bin | lat | old | 3/3 | -0.78 | -1.62 | +2.37 | +1.62 | 3/3 | 76.4% | +29.4% |
| r8w2 | bin | lat | old+shrink | 3/3 | -0.92 | -1.97 | +2.41 | +1.44 | 3/3 | 79.0% | +33.5% |
| tiny | bin | ene | b90 | 0/3 | all fell back | | | | | | |
| tiny | bin | ene | b90+shrink | 0/3 | all fell back | | | | | | |
| tiny | bin | ene | b95 | 0/3 | all fell back | | | | | | |
| tiny | bin | ene | b95+shrink | 0/3 | all fell back | | | | | | |
| tiny | bin | ene | old | 0/3 | all fell back | | | | | | |
| tiny | bin | ene | old+shrink | 0/3 | all fell back | | | | | | |
| tiny | bin | lat | b90 | 0/3 | all fell back | | | | | | |
| tiny | bin | lat | b90+shrink | 1/3 | -0.15 | -0.81 | +1.78 | +1.18 | 0/1 | 51.2% | -0.1% |
| tiny | bin | lat | b95 | 0/3 | all fell back | | | | | | |
| tiny | bin | lat | b95+shrink | 0/3 | all fell back | | | | | | |
| tiny | bin | lat | old | 2/3 | -0.82 | -1.10 | +1.30 | +1.08 | 1/2 | 54.9% | +3.7% |
| tiny | bin | lat | old+shrink | 3/3 | -0.65 | -1.27 | +1.49 | +0.98 | 2/3 | 58.0% | +5.3% |
| r8w2 | knn10 | ene | b90 | 1/3 | -0.20 | -0.57 | +2.48 | +2.18 | 0/1 | 63.6% | +4.2% |
| r8w2 | knn10 | ene | b90+shrink | 0/3 | all fell back | | | | | | |
| r8w2 | knn10 | ene | b95 | 0/3 | all fell back | | | | | | |
| r8w2 | knn10 | ene | b95+shrink | 0/3 | all fell back | | | | | | |
| r8w2 | knn10 | ene | old | 3/3 | -0.80 | -1.80 | +2.57 | +1.60 | 3/3 | 78.4% | +19.7% |
| r8w2 | knn10 | ene | old+shrink | 3/3 | -0.83 | -1.56 | +2.42 | +1.74 | 3/3 | 77.4% | +16.3% |
| r8w2 | knn10 | lat | b90 | 2/3 | -0.07 | -0.68 | +2.70 | +2.19 | 0/2 | 65.7% | +20.7% |
| r8w2 | knn10 | lat | b90+shrink | 2/3 | -0.08 | -0.70 | +2.51 | +2.02 | 0/2 | 63.7% | +16.7% |
| r8w2 | knn10 | lat | b95 | 1/3 | +0.00 | -0.46 | +2.52 | +2.16 | 0/1 | 59.9% | +14.9% |
| r8w2 | knn10 | lat | b95+shrink | 1/3 | +0.15 | -0.47 | +2.07 | +1.58 | 0/1 | 51.1% | -0.1% |
| r8w2 | knn10 | lat | old | 3/3 | -0.87 | -2.02 | +2.58 | +1.50 | 3/3 | 79.7% | +36.5% |
| r8w2 | knn10 | lat | old+shrink | 3/3 | -0.80 | -2.11 | +2.65 | +1.42 | 3/3 | 80.6% | +36.5% |
| tiny | knn10 | ene | b90 | 0/3 | all fell back | | | | | | |
| tiny | knn10 | ene | b90+shrink | 0/3 | all fell back | | | | | | |
| tiny | knn10 | ene | b95 | 0/3 | all fell back | | | | | | |
| tiny | knn10 | ene | b95+shrink | 0/3 | all fell back | | | | | | |
| tiny | knn10 | ene | old | 0/3 | all fell back | | | | | | |
| tiny | knn10 | ene | old+shrink | 0/3 | all fell back | | | | | | |
| tiny | knn10 | lat | b90 | 0/3 | all fell back | | | | | | |
| tiny | knn10 | lat | b90+shrink | 0/3 | all fell back | | | | | | |
| tiny | knn10 | lat | b95 | 0/3 | all fell back | | | | | | |
| tiny | knn10 | lat | b95+shrink | 0/3 | all fell back | | | | | | |
| tiny | knn10 | lat | old | 2/3 | -0.75 | -1.07 | +1.23 | +0.97 | 1/2 | 50.7% | +1.1% |
| tiny | knn10 | lat | old+shrink | 2/3 | -0.88 | -1.12 | +1.07 | +0.92 | 2/2 | 52.5% | +0.7% |
| r8w2 | knn30 | ene | b90 | 1/3 | -0.15 | -0.64 | +2.44 | +2.01 | 0/1 | 62.2% | +1.2% |
| r8w2 | knn30 | ene | b90+shrink | 0/3 | all fell back | | | | | | |
| r8w2 | knn30 | ene | b95 | 0/3 | all fell back | | | | | | |
| r8w2 | knn30 | ene | b95+shrink | 0/3 | all fell back | | | | | | |
| r8w2 | knn30 | ene | old | 3/3 | -0.98 | -1.57 | +2.28 | +1.75 | 3/3 | 77.0% | +17.3% |
| r8w2 | knn30 | ene | old+shrink | 3/3 | -0.70 | -1.30 | +2.31 | +1.77 | 2/3 | 72.6% | +10.1% |
| r8w2 | knn30 | lat | b90 | 2/3 | -0.15 | -0.92 | +2.62 | +1.93 | 1/2 | 65.5% | +20.6% |
| r8w2 | knn30 | lat | b90+shrink | 2/3 | -0.10 | -0.82 | +2.59 | +1.97 | 1/2 | 65.2% | +18.8% |
| r8w2 | knn30 | lat | b95 | 2/3 | +0.00 | -0.38 | +2.30 | +2.01 | 0/2 | 56.4% | +9.5% |
| r8w2 | knn30 | lat | b95+shrink | 2/3 | +0.05 | -0.32 | +2.28 | +2.02 | 0/2 | 56.2% | +7.6% |
| r8w2 | knn30 | lat | old | 3/3 | -0.88 | -1.74 | +2.45 | +1.68 | 3/3 | 77.8% | +34.0% |
| r8w2 | knn30 | lat | old+shrink | 3/3 | -0.78 | -1.68 | +2.47 | +1.65 | 3/3 | 76.7% | +31.8% |
| tiny | knn30 | ene | b90 | 0/3 | all fell back | | | | | | |
| tiny | knn30 | ene | b90+shrink | 0/3 | all fell back | | | | | | |
| tiny | knn30 | ene | b95 | 0/3 | all fell back | | | | | | |
| tiny | knn30 | ene | b95+shrink | 0/3 | all fell back | | | | | | |
| tiny | knn30 | ene | old | 0/3 | all fell back | | | | | | |
| tiny | knn30 | ene | old+shrink | 0/3 | all fell back | | | | | | |
| tiny | knn30 | lat | b90 | 0/3 | all fell back | | | | | | |
| tiny | knn30 | lat | b90+shrink | 0/3 | all fell back | | | | | | |
| tiny | knn30 | lat | b95 | 0/3 | all fell back | | | | | | |
| tiny | knn30 | lat | b95+shrink | 0/3 | all fell back | | | | | | |
| tiny | knn30 | lat | old | 3/3 | -0.73 | -1.34 | +1.57 | +1.07 | 3/3 | 59.4% | +9.6% |
| tiny | knn30 | lat | old+shrink | 3/3 | -0.93 | -1.43 | +1.30 | +0.92 | 3/3 | 59.9% | +7.9% |
| r8w2 | lmargin | ene | b90 | 0/3 | all fell back | | | | | | |
| r8w2 | lmargin | ene | b90+shrink | 0/3 | all fell back | | | | | | |
| r8w2 | lmargin | ene | b95 | 0/3 | all fell back | | | | | | |
| r8w2 | lmargin | ene | b95+shrink | 0/3 | all fell back | | | | | | |
| r8w2 | lmargin | ene | old | 2/3 | -0.78 | -1.21 | +2.44 | +2.04 | 2/2 | 78.9% | +7.7% |
| r8w2 | lmargin | ene | old+shrink | 2/3 | -0.70 | -1.25 | +2.50 | +1.99 | 2/2 | 78.8% | +7.1% |
| r8w2 | lmargin | lat | b90 | 3/3 | +0.13 | -0.78 | +2.64 | +1.90 | 1/3 | 65.5% | +13.6% |
| r8w2 | lmargin | lat | b90+shrink | 3/3 | +0.07 | -0.79 | +2.56 | +1.87 | 1/3 | 65.2% | +13.1% |
| r8w2 | lmargin | lat | b95 | 3/3 | +0.12 | -0.45 | +2.43 | +2.04 | 0/3 | 61.2% | +9.1% |
| r8w2 | lmargin | lat | b95+shrink | 3/3 | +0.18 | -0.20 | +2.30 | +2.09 | 0/3 | 56.4% | +4.1% |
| r8w2 | lmargin | lat | old | 3/3 | -0.37 | -1.43 | +2.65 | +1.75 | 3/3 | 77.0% | +25.5% |
| r8w2 | lmargin | lat | old+shrink | 3/3 | -0.33 | -1.45 | +2.67 | +1.73 | 3/3 | 76.9% | +25.3% |
| tiny | lmargin | ene | b90 | 0/3 | all fell back | | | | | | |
| tiny | lmargin | ene | b90+shrink | 0/3 | all fell back | | | | | | |
| tiny | lmargin | ene | b95 | 0/3 | all fell back | | | | | | |
| tiny | lmargin | ene | b95+shrink | 0/3 | all fell back | | | | | | |
| tiny | lmargin | ene | old | 0/3 | all fell back | | | | | | |
| tiny | lmargin | ene | old+shrink | 0/3 | all fell back | | | | | | |
| tiny | lmargin | lat | b90 | 0/3 | all fell back | | | | | | |
| tiny | lmargin | lat | b90+shrink | 0/3 | all fell back | | | | | | |
| tiny | lmargin | lat | b95 | 0/3 | all fell back | | | | | | |
| tiny | lmargin | lat | b95+shrink | 0/3 | all fell back | | | | | | |
| tiny | lmargin | lat | old | 0/3 | all fell back | | | | | | |
| tiny | lmargin | lat | old+shrink | 0/3 | all fell back | | | | | | |
| r8w2 | prob | ene | b90 | 0/3 | all fell back | | | | | | |
| r8w2 | prob | ene | b90+shrink | 0/3 | all fell back | | | | | | |
| r8w2 | prob | ene | b95 | 0/3 | all fell back | | | | | | |
| r8w2 | prob | ene | b95+shrink | 0/3 | all fell back | | | | | | |
| r8w2 | prob | ene | old | 0/3 | all fell back | | | | | | |
| r8w2 | prob | ene | old+shrink | 0/3 | all fell back | | | | | | |
| r8w2 | prob | lat | b90 | 0/3 | all fell back | | | | | | |
| r8w2 | prob | lat | b90+shrink | 0/3 | all fell back | | | | | | |
| r8w2 | prob | lat | b95 | 0/3 | all fell back | | | | | | |
| r8w2 | prob | lat | b95+shrink | 0/3 | all fell back | | | | | | |
| r8w2 | prob | lat | old | 0/3 | all fell back | | | | | | |
| r8w2 | prob | lat | old+shrink | 1/3 | -0.90 | -2.08 | +1.93 | +1.21 | 1/1 | 82.6% | +24.5% |
| tiny | prob | ene | b90 | 0/3 | all fell back | | | | | | |
| tiny | prob | ene | b90+shrink | 0/3 | all fell back | | | | | | |
| tiny | prob | ene | b95 | 0/3 | all fell back | | | | | | |
| tiny | prob | ene | b95+shrink | 0/3 | all fell back | | | | | | |
| tiny | prob | ene | old | 0/3 | all fell back | | | | | | |
| tiny | prob | ene | old+shrink | 0/3 | all fell back | | | | | | |
| tiny | prob | lat | b90 | 0/3 | all fell back | | | | | | |
| tiny | prob | lat | b90+shrink | 0/3 | all fell back | | | | | | |
| tiny | prob | lat | b95 | 0/3 | all fell back | | | | | | |
| tiny | prob | lat | b95+shrink | 0/3 | all fell back | | | | | | |
| tiny | prob | lat | old | 0/3 | all fell back | | | | | | |
| tiny | prob | lat | old+shrink | 0/3 | all fell back | | | | | | |

Aggregate over all score heads, backbones, objectives and seeds:

| lock rule | locks | routed | test gap < -1 pp (of routed) | mean cal lift (routed) | mean test lift (routed) |
|---|---|---|---|---|---|
| b90 | 60 | 11 | 2 | +2.51 | +1.97 |
| b90+shrink | 60 | 11 | 3 | +2.54 | +1.90 |
| b95 | 60 | 8 | 0 | +2.34 | +1.96 |
| b95+shrink | 60 | 8 | 1 | +2.46 | +1.97 |
| old | 60 | 29 | 27 | +2.23 | +1.54 |
| old+shrink | 60 | 32 | 30 | +2.17 | +1.47 |

## Detail: every locked policy, seed 42 (and forced arms of fallbacks)

saving columns: lock objective, A40-share router / PC-timed router / direct-call basis (A40 share) / no router charge. shuffle = routed minus difficulty-matched shuffle control.

| bb | variant | lock | obj | arm | policy | cal gap | test gap | lift | shuffle added [CI] | leave | sav A40 | sav PC | sav direct | sav no router | other objective sav (A40) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| r8w2 | bin (control = previous B1 router) | b90 | ene | locked (FB) | fixed R101 | +0.00 | +0.00 | +0.00 | +0.00 [+0.00, +0.00] | 0.0% | -56.1% | -61.5% | -14.0% | -42.1% | -44.1% |
| r8w2 | bin (control = previous B1 router) | b90+shrink | ene | locked (FB) | fixed R101 | +0.00 | +0.00 | +0.00 | +0.00 [+0.00, +0.00] | 0.0% | -56.1% | -61.5% | -14.0% | -42.1% | -44.1% |
| r8w2 | bin (control = previous B1 router) | b90 | lat | locked (FB) | fixed R101 | +0.00 | +0.00 | +0.00 | +0.00 [+0.00, +0.00] | 0.0% | -44.1% | -44.3% | -14.0% | -30.1% | -56.1% |
| r8w2 | bin (control = previous B1 router) | b90+shrink | lat | locked | m=0.005 | -0.10 | -0.28 | +2.13 | +2.25 [+1.83, +2.68] | 61.2% | +9.4% | +9.2% | +25.2% | +23.4% | -8.1% |
| r8w2 | bin (control = previous B1 router) | b95 | ene | locked (FB) | fixed R101 | +0.00 | +0.00 | +0.00 | +0.00 [+0.00, +0.00] | 0.0% | -56.1% | -61.5% | -14.0% | -42.1% | -44.1% |
| r8w2 | bin (control = previous B1 router) | b95+shrink | ene | locked (FB) | fixed R101 | +0.00 | +0.00 | +0.00 | +0.00 [+0.00, +0.00] | 0.0% | -56.1% | -61.5% | -14.0% | -42.1% | -44.1% |
| r8w2 | bin (control = previous B1 router) | b95 | lat | locked (FB) | fixed R101 | +0.00 | +0.00 | +0.00 | +0.00 [+0.00, +0.00] | 0.0% | -44.1% | -44.3% | -14.0% | -30.1% | -56.1% |
| r8w2 | bin (control = previous B1 router) | b95+shrink | lat | locked (FB) | fixed R101 | +0.00 | +0.00 | +0.00 | +0.00 [+0.00, +0.00] | 0.0% | -44.1% | -44.3% | -14.0% | -30.1% | -56.1% |
| r8w2 | bin (control = previous B1 router) | old | ene | forced | m=0.005 | -0.85 | -0.83 | +1.57 | +1.64 [+1.18, +2.10] | 64.7% | -13.1% | -18.5% | +27.4% | +0.9% | +7.0% |
| r8w2 | bin (control = previous B1 router) | old | ene | locked (FB) | fixed R101 | +0.00 | +0.00 | +0.00 | +0.00 [+0.00, +0.00] | 0.0% | -56.1% | -61.5% | -14.0% | -42.1% | -44.1% |
| r8w2 | bin (control = previous B1 router) | old+shrink | ene | locked | m=0.025 | -0.55 | -1.67 | +1.51 | +1.60 [+1.09, +2.09] | 76.9% | +10.5% | +5.2% | +41.3% | +24.5% | +27.6% |
| r8w2 | bin (control = previous B1 router) | old | lat | locked | m=0.025 | -0.95 | -2.02 | +1.32 | +1.34 [+0.89, +1.84] | 81.5% | +31.2% | +30.9% | +40.7% | +45.2% | +13.4% |
| r8w2 | bin (control = previous B1 router) | old+shrink | lat | locked | m=0.035 | -1.00 | -2.15 | +1.33 | +1.38 [+0.89, +1.85] | 82.1% | +35.1% | +34.9% | +43.1% | +49.1% | +20.4% |
| tiny | bin (control = previous B1 router) | b90 | ene | forced | m=0.0 | -0.40 | -0.49 | +0.90 | +0.93 [+0.54, +1.30] | 37.2% | -34.8% | -42.6% | +11.2% | -20.8% | -14.9% |
| tiny | bin (control = previous B1 router) | b90+shrink | ene | forced | m=0.0 | -0.20 | -0.04 | +1.11 | +1.15 [+0.82, +1.50] | 30.1% | -35.7% | -43.5% | +7.3% | -21.7% | -18.5% |
| tiny | bin (control = previous B1 router) | b90 | ene | locked (FB) | fixed R101 | +0.00 | +0.00 | +0.00 | +0.00 [+0.00, +0.00] | 0.0% | -56.1% | -63.9% | -14.0% | -42.1% | -44.1% |
| tiny | bin (control = previous B1 router) | b90+shrink | ene | locked (FB) | fixed R101 | +0.00 | +0.00 | +0.00 | +0.00 [+0.00, +0.00] | 0.0% | -56.1% | -63.9% | -14.0% | -42.1% | -44.1% |
| tiny | bin (control = previous B1 router) | b90 | lat | forced | m=0.0 | -0.35 | -0.61 | +0.84 | +0.87 [+0.48, +1.24] | 37.2% | -13.5% | -10.3% | +9.3% | +0.5% | -30.9% |
| tiny | bin (control = previous B1 router) | b90+shrink | lat | forced | m=0.0 | +0.05 | -0.19 | +1.01 | +1.04 [+0.71, +1.40] | 30.1% | -17.6% | -14.4% | +5.5% | -3.6% | -33.2% |
| tiny | bin (control = previous B1 router) | b90 | lat | locked (FB) | fixed R101 | +0.00 | +0.00 | +0.00 | +0.00 [+0.00, +0.00] | 0.0% | -44.1% | -40.9% | -14.0% | -30.1% | -56.1% |
| tiny | bin (control = previous B1 router) | b90+shrink | lat | locked (FB) | fixed R101 | +0.00 | +0.00 | +0.00 | +0.00 [+0.00, +0.00] | 0.0% | -44.1% | -40.9% | -14.0% | -30.1% | -56.1% |
| tiny | bin (control = previous B1 router) | b95+shrink | ene | forced | m=0.0 | -0.20 | -0.04 | +1.11 | +1.15 [+0.82, +1.50] | 30.1% | -35.7% | -43.5% | +7.3% | -21.7% | -18.5% |
| tiny | bin (control = previous B1 router) | b95 | ene | locked (FB) | fixed R101 | +0.00 | +0.00 | +0.00 | +0.00 [+0.00, +0.00] | 0.0% | -56.1% | -63.9% | -14.0% | -42.1% | -44.1% |
| tiny | bin (control = previous B1 router) | b95+shrink | ene | locked (FB) | fixed R101 | +0.00 | +0.00 | +0.00 | +0.00 [+0.00, +0.00] | 0.0% | -56.1% | -63.9% | -14.0% | -42.1% | -44.1% |
| tiny | bin (control = previous B1 router) | b95+shrink | lat | forced | m=0.0 | +0.05 | -0.19 | +1.01 | +1.04 [+0.71, +1.40] | 30.1% | -17.6% | -14.4% | +5.5% | -3.6% | -33.2% |
| tiny | bin (control = previous B1 router) | b95 | lat | locked (FB) | fixed R101 | +0.00 | +0.00 | +0.00 | +0.00 [+0.00, +0.00] | 0.0% | -44.1% | -40.9% | -14.0% | -30.1% | -56.1% |
| tiny | bin (control = previous B1 router) | b95+shrink | lat | locked (FB) | fixed R101 | +0.00 | +0.00 | +0.00 | +0.00 [+0.00, +0.00] | 0.0% | -44.1% | -40.9% | -14.0% | -30.1% | -56.1% |
| tiny | bin (control = previous B1 router) | old | ene | forced | m=0.01 | -0.65 | -0.86 | +1.02 | +1.06 [+0.61, +1.47] | 49.2% | -24.5% | -32.3% | +19.8% | -10.5% | -3.9% |
| tiny | bin (control = previous B1 router) | old+shrink | ene | forced | m=0.015 | -0.80 | -0.86 | +1.00 | +1.04 [+0.65, +1.45] | 48.2% | -21.7% | -29.4% | +19.7% | -7.7% | -2.8% |
| tiny | bin (control = previous B1 router) | old | ene | locked (FB) | fixed R101 | +0.00 | +0.00 | +0.00 | +0.00 [+0.00, +0.00] | 0.0% | -56.1% | -63.9% | -14.0% | -42.1% | -44.1% |
| tiny | bin (control = previous B1 router) | old+shrink | ene | locked (FB) | fixed R101 | +0.00 | +0.00 | +0.00 | +0.00 [+0.00, +0.00] | 0.0% | -56.1% | -63.9% | -14.0% | -42.1% | -44.1% |
| tiny | bin (control = previous B1 router) | old | lat | locked | m=0.015 | -0.75 | -1.29 | +0.90 | +0.93 [+0.46, +1.36] | 54.9% | +3.2% | +6.4% | +21.3% | +17.2% | -14.4% |
| tiny | bin (control = previous B1 router) | old+shrink | lat | locked | m=0.02 | -0.95 | -1.26 | +0.93 | +0.97 [+0.51, +1.40] | 54.9% | +4.1% | +7.2% | +21.5% | +18.1% | -13.0% |
| r8w2 | knn10 (smoothed corr., k=10) | b90+shrink | ene | forced | m=0.0 | +0.05 | +0.04 | +1.38 | +1.52 [+1.14, +1.89] | 39.0% | -37.0% | -42.4% | +11.5% | -23.0% | -15.7% |
| r8w2 | knn10 (smoothed corr., k=10) | b90 | ene | locked (FB) | fixed R101 | +0.00 | +0.00 | +0.00 | +0.00 [+0.00, +0.00] | 0.0% | -56.1% | -61.5% | -14.0% | -42.1% | -44.1% |
| r8w2 | knn10 (smoothed corr., k=10) | b90+shrink | ene | locked (FB) | fixed R101 | +0.00 | +0.00 | +0.00 | +0.00 [+0.00, +0.00] | 0.0% | -56.1% | -61.5% | -14.0% | -42.1% | -44.1% |
| r8w2 | knn10 (smoothed corr., k=10) | b90+shrink | lat | forced | m=0.0 | -0.10 | -0.13 | +1.26 | +1.40 [+1.04, +1.75] | 39.0% | -14.8% | -15.0% | +8.3% | -0.8% | -34.2% |
| r8w2 | knn10 (smoothed corr., k=10) | b90 | lat | locked (FB) | fixed R101 | +0.00 | +0.00 | +0.00 | +0.00 [+0.00, +0.00] | 0.0% | -44.1% | -44.3% | -14.0% | -30.1% | -56.1% |
| r8w2 | knn10 (smoothed corr., k=10) | b90+shrink | lat | locked (FB) | fixed R101 | +0.00 | +0.00 | +0.00 | +0.00 [+0.00, +0.00] | 0.0% | -44.1% | -44.3% | -14.0% | -30.1% | -56.1% |
| r8w2 | knn10 (smoothed corr., k=10) | b95+shrink | ene | forced | m=0.0 | +0.05 | +0.04 | +1.38 | +1.52 [+1.14, +1.89] | 39.0% | -37.0% | -42.4% | +11.5% | -23.0% | -15.7% |
| r8w2 | knn10 (smoothed corr., k=10) | b95 | ene | locked (FB) | fixed R101 | +0.00 | +0.00 | +0.00 | +0.00 [+0.00, +0.00] | 0.0% | -56.1% | -61.5% | -14.0% | -42.1% | -44.1% |
| r8w2 | knn10 (smoothed corr., k=10) | b95+shrink | ene | locked (FB) | fixed R101 | +0.00 | +0.00 | +0.00 | +0.00 [+0.00, +0.00] | 0.0% | -56.1% | -61.5% | -14.0% | -42.1% | -44.1% |
| r8w2 | knn10 (smoothed corr., k=10) | b95+shrink | lat | forced | m=0.0 | -0.10 | -0.13 | +1.26 | +1.40 [+1.04, +1.75] | 39.0% | -14.8% | -15.0% | +8.3% | -0.8% | -34.2% |
| r8w2 | knn10 (smoothed corr., k=10) | b95 | lat | locked (FB) | fixed R101 | +0.00 | +0.00 | +0.00 | +0.00 [+0.00, +0.00] | 0.0% | -44.1% | -44.3% | -14.0% | -30.1% | -56.1% |
| r8w2 | knn10 (smoothed corr., k=10) | b95+shrink | lat | locked (FB) | fixed R101 | +0.00 | +0.00 | +0.00 | +0.00 [+0.00, +0.00] | 0.0% | -44.1% | -44.3% | -14.0% | -30.1% | -56.1% |
| r8w2 | knn10 (smoothed corr., k=10) | old | ene | locked | m=0.045 | -0.80 | -1.89 | +1.62 | +1.69 [+1.24, +2.19] | 80.9% | +22.2% | +16.8% | +46.5% | +36.2% | +36.5% |
| r8w2 | knn10 (smoothed corr., k=10) | old+shrink | ene | locked | m=0.045 | -0.95 | -1.82 | +1.68 | +1.74 [+1.28, +2.21] | 81.6% | +21.0% | +15.7% | +46.7% | +35.0% | +36.2% |
| r8w2 | knn10 (smoothed corr., k=10) | old | lat | locked | m=0.045 | -0.70 | -2.08 | +1.48 | +1.57 [+1.09, +2.09] | 80.9% | +37.3% | +37.1% | +44.5% | +51.3% | +24.6% |
| r8w2 | knn10 (smoothed corr., k=10) | old+shrink | lat | locked | m=0.05 | -0.95 | -2.29 | +1.38 | +1.44 [+0.96, +1.92] | 83.9% | +39.7% | +39.5% | +46.3% | +53.7% | +26.7% |
| tiny | knn10 (smoothed corr., k=10) | b90+shrink | ene | forced | m=0.005 | -0.25 | -0.35 | +1.05 | +1.08 [+0.72, +1.44] | 36.7% | -29.3% | -37.1% | +11.3% | -15.3% | -12.7% |
| tiny | knn10 (smoothed corr., k=10) | b90 | ene | locked (FB) | fixed R101 | +0.00 | +0.00 | +0.00 | +0.00 [+0.00, +0.00] | 0.0% | -56.1% | -63.9% | -14.0% | -42.1% | -44.1% |
| tiny | knn10 (smoothed corr., k=10) | b90+shrink | ene | locked (FB) | fixed R101 | +0.00 | +0.00 | +0.00 | +0.00 [+0.00, +0.00] | 0.0% | -56.1% | -63.9% | -14.0% | -42.1% | -44.1% |
| tiny | knn10 (smoothed corr., k=10) | b90+shrink | lat | forced | m=0.0 | -0.40 | -0.31 | +0.82 | +0.85 [+0.49, +1.18] | 29.4% | -18.7% | -15.5% | +4.5% | -4.7% | -33.8% |
| tiny | knn10 (smoothed corr., k=10) | b90 | lat | locked (FB) | fixed R101 | +0.00 | +0.00 | +0.00 | +0.00 [+0.00, +0.00] | 0.0% | -44.1% | -40.9% | -14.0% | -30.1% | -56.1% |
| tiny | knn10 (smoothed corr., k=10) | b90+shrink | lat | locked (FB) | fixed R101 | +0.00 | +0.00 | +0.00 | +0.00 [+0.00, +0.00] | 0.0% | -44.1% | -40.9% | -14.0% | -30.1% | -56.1% |
| tiny | knn10 (smoothed corr., k=10) | b95+shrink | ene | forced | m=0.0 | -0.30 | -0.24 | +0.87 | +0.90 [+0.55, +1.23] | 29.4% | -35.3% | -43.1% | +6.3% | -21.3% | -19.2% |
| tiny | knn10 (smoothed corr., k=10) | b95 | ene | locked (FB) | fixed R101 | +0.00 | +0.00 | +0.00 | +0.00 [+0.00, +0.00] | 0.0% | -56.1% | -63.9% | -14.0% | -42.1% | -44.1% |
| tiny | knn10 (smoothed corr., k=10) | b95+shrink | ene | locked (FB) | fixed R101 | +0.00 | +0.00 | +0.00 | +0.00 [+0.00, +0.00] | 0.0% | -56.1% | -63.9% | -14.0% | -42.1% | -44.1% |
| tiny | knn10 (smoothed corr., k=10) | b95 | lat | locked (FB) | fixed R101 | +0.00 | +0.00 | +0.00 | +0.00 [+0.00, +0.00] | 0.0% | -44.1% | -40.9% | -14.0% | -30.1% | -56.1% |
| tiny | knn10 (smoothed corr., k=10) | b95+shrink | lat | locked (FB) | fixed R101 | +0.00 | +0.00 | +0.00 | +0.00 [+0.00, +0.00] | 0.0% | -44.1% | -40.9% | -14.0% | -30.1% | -56.1% |
| tiny | knn10 (smoothed corr., k=10) | old | ene | forced | m=0.005 | -0.65 | -0.78 | +0.94 | +0.97 [+0.57, +1.40] | 44.8% | -23.0% | -30.8% | +16.7% | -9.0% | -5.8% |
| tiny | knn10 (smoothed corr., k=10) | old+shrink | ene | forced | m=0.02 | -0.90 | -1.51 | +0.74 | +0.76 [+0.35, +1.25] | 58.7% | -12.6% | -20.4% | +26.4% | +1.4% | +6.2% |
| tiny | knn10 (smoothed corr., k=10) | old | ene | locked (FB) | fixed R101 | +0.00 | +0.00 | +0.00 | +0.00 [+0.00, +0.00] | 0.0% | -56.1% | -63.9% | -14.0% | -42.1% | -44.1% |
| tiny | knn10 (smoothed corr., k=10) | old+shrink | ene | locked (FB) | fixed R101 | +0.00 | +0.00 | +0.00 | +0.00 [+0.00, +0.00] | 0.0% | -56.1% | -63.9% | -14.0% | -42.1% | -44.1% |
| tiny | knn10 (smoothed corr., k=10) | old | lat | forced | m=0.005 | -0.75 | -0.78 | +1.00 | +1.02 [+0.62, +1.45] | 44.8% | -4.7% | -1.6% | +14.8% | +9.3% | -19.9% |
| tiny | knn10 (smoothed corr., k=10) | old | lat | locked (FB) | fixed R101 | +0.00 | +0.00 | +0.00 | +0.00 [+0.00, +0.00] | 0.0% | -44.1% | -40.9% | -14.0% | -30.1% | -56.1% |
| tiny | knn10 (smoothed corr., k=10) | old+shrink | lat | locked | m=0.015 | -0.95 | -1.06 | +0.96 | +0.98 [+0.56, +1.43] | 51.3% | +1.2% | +4.3% | +18.8% | +15.2% | -14.5% |
| r8w2 | knn30 (smoothed corr., k=30) | b90+shrink | ene | forced | m=0.005 | -0.15 | -0.04 | +1.76 | +1.91 [+1.52, +2.30] | 48.6% | -24.3% | -29.7% | +18.8% | -10.3% | -4.8% |
| r8w2 | knn30 (smoothed corr., k=30) | b90 | ene | locked (FB) | fixed R101 | +0.00 | +0.00 | +0.00 | +0.00 [+0.00, +0.00] | 0.0% | -56.1% | -61.5% | -14.0% | -42.1% | -44.1% |
| r8w2 | knn30 (smoothed corr., k=30) | b90+shrink | ene | locked (FB) | fixed R101 | +0.00 | +0.00 | +0.00 | +0.00 [+0.00, +0.00] | 0.0% | -56.1% | -61.5% | -14.0% | -42.1% | -44.1% |
| r8w2 | knn30 (smoothed corr., k=30) | b90+shrink | lat | forced | m=0.005 | -0.25 | -0.05 | +1.84 | +1.98 [+1.58, +2.35] | 48.6% | -3.6% | -3.8% | +16.1% | +10.4% | -20.7% |
| r8w2 | knn30 (smoothed corr., k=30) | b90 | lat | locked (FB) | fixed R101 | +0.00 | +0.00 | +0.00 | +0.00 [+0.00, +0.00] | 0.0% | -44.1% | -44.3% | -14.0% | -30.1% | -56.1% |
| r8w2 | knn30 (smoothed corr., k=30) | b90+shrink | lat | locked (FB) | fixed R101 | +0.00 | +0.00 | +0.00 | +0.00 [+0.00, +0.00] | 0.0% | -44.1% | -44.3% | -14.0% | -30.1% | -56.1% |
| r8w2 | knn30 (smoothed corr., k=30) | b95+shrink | ene | forced | m=0.0 | -0.25 | +0.23 | +1.42 | +1.56 [+1.19, +1.88] | 34.6% | -37.6% | -43.0% | +8.0% | -23.6% | -18.9% |
| r8w2 | knn30 (smoothed corr., k=30) | b95 | ene | locked (FB) | fixed R101 | +0.00 | +0.00 | +0.00 | +0.00 [+0.00, +0.00] | 0.0% | -56.1% | -61.5% | -14.0% | -42.1% | -44.1% |
| r8w2 | knn30 (smoothed corr., k=30) | b95+shrink | ene | locked (FB) | fixed R101 | +0.00 | +0.00 | +0.00 | +0.00 [+0.00, +0.00] | 0.0% | -56.1% | -61.5% | -14.0% | -42.1% | -44.1% |
| r8w2 | knn30 (smoothed corr., k=30) | b95+shrink | lat | forced | m=0.0 | -0.25 | +0.03 | +1.28 | +1.42 [+1.04, +1.77] | 34.6% | -18.1% | -18.3% | +5.6% | -4.1% | -35.1% |
| r8w2 | knn30 (smoothed corr., k=30) | b95 | lat | locked (FB) | fixed R101 | +0.00 | +0.00 | +0.00 | +0.00 [+0.00, +0.00] | 0.0% | -44.1% | -44.3% | -14.0% | -30.1% | -56.1% |
| r8w2 | knn30 (smoothed corr., k=30) | b95+shrink | lat | locked (FB) | fixed R101 | +0.00 | +0.00 | +0.00 | +0.00 [+0.00, +0.00] | 0.0% | -44.1% | -44.3% | -14.0% | -30.1% | -56.1% |
| r8w2 | knn30 (smoothed corr., k=30) | old | ene | locked | m=0.03 | -1.00 | -1.47 | +1.68 | +1.77 [+1.30, +2.24] | 73.7% | +13.3% | +8.0% | +40.4% | +27.3% | +27.9% |
| r8w2 | knn30 (smoothed corr., k=30) | old+shrink | ene | locked | m=0.03 | -0.55 | -1.27 | +1.82 | +1.91 [+1.43, +2.38] | 73.3% | +11.0% | +5.6% | +39.7% | +25.0% | +26.5% |
| r8w2 | knn30 (smoothed corr., k=30) | old | lat | locked | m=0.035 | -0.90 | -1.71 | +1.60 | +1.69 [+1.22, +2.19] | 76.1% | +31.5% | +31.2% | +40.3% | +45.5% | +18.4% |
| r8w2 | knn30 (smoothed corr., k=30) | old+shrink | lat | locked | m=0.035 | -1.00 | -1.70 | +1.59 | +1.69 [+1.20, +2.14] | 76.2% | +30.7% | +30.5% | +39.9% | +44.7% | +17.3% |
| tiny | knn30 (smoothed corr., k=30) | b90 | ene | forced | m=0.0 | -0.15 | -0.08 | +1.13 | +1.16 [+0.79, +1.53] | 32.0% | -33.8% | -41.6% | +8.0% | -19.8% | -17.2% |
| tiny | knn30 (smoothed corr., k=30) | b90+shrink | ene | forced | m=0.005 | -0.15 | -0.07 | +1.08 | +1.10 [+0.76, +1.45] | 30.6% | -35.4% | -43.2% | +7.4% | -21.4% | -18.3% |
| tiny | knn30 (smoothed corr., k=30) | b90 | ene | locked (FB) | fixed R101 | +0.00 | +0.00 | +0.00 | +0.00 [+0.00, +0.00] | 0.0% | -56.1% | -63.9% | -14.0% | -42.1% | -44.1% |
| tiny | knn30 (smoothed corr., k=30) | b90+shrink | ene | locked (FB) | fixed R101 | +0.00 | +0.00 | +0.00 | +0.00 [+0.00, +0.00] | 0.0% | -56.1% | -63.9% | -14.0% | -42.1% | -44.1% |
| tiny | knn30 (smoothed corr., k=30) | b90 | lat | forced | m=0.0 | -0.25 | -0.24 | +1.02 | +1.05 [+0.70, +1.40] | 32.0% | -16.4% | -13.3% | +6.4% | -2.4% | -31.5% |
| tiny | knn30 (smoothed corr., k=30) | b90+shrink | lat | forced | m=0.005 | -0.15 | -0.14 | +1.04 | +1.06 [+0.73, +1.39] | 30.6% | -17.5% | -14.3% | +5.5% | -3.5% | -33.0% |
| tiny | knn30 (smoothed corr., k=30) | b90 | lat | locked (FB) | fixed R101 | +0.00 | +0.00 | +0.00 | +0.00 [+0.00, +0.00] | 0.0% | -44.1% | -40.9% | -14.0% | -30.1% | -56.1% |
| tiny | knn30 (smoothed corr., k=30) | b90+shrink | lat | locked (FB) | fixed R101 | +0.00 | +0.00 | +0.00 | +0.00 [+0.00, +0.00] | 0.0% | -44.1% | -40.9% | -14.0% | -30.1% | -56.1% |
| tiny | knn30 (smoothed corr., k=30) | b95 | ene | forced | m=0.0 | -0.15 | -0.08 | +1.13 | +1.16 [+0.79, +1.53] | 32.0% | -33.8% | -41.6% | +8.0% | -19.8% | -17.2% |
| tiny | knn30 (smoothed corr., k=30) | b95+shrink | ene | forced | m=0.005 | -0.15 | -0.07 | +1.08 | +1.10 [+0.76, +1.45] | 30.6% | -35.4% | -43.2% | +7.4% | -21.4% | -18.3% |
| tiny | knn30 (smoothed corr., k=30) | b95 | ene | locked (FB) | fixed R101 | +0.00 | +0.00 | +0.00 | +0.00 [+0.00, +0.00] | 0.0% | -56.1% | -63.9% | -14.0% | -42.1% | -44.1% |
| tiny | knn30 (smoothed corr., k=30) | b95+shrink | ene | locked (FB) | fixed R101 | +0.00 | +0.00 | +0.00 | +0.00 [+0.00, +0.00] | 0.0% | -56.1% | -63.9% | -14.0% | -42.1% | -44.1% |
| tiny | knn30 (smoothed corr., k=30) | b95 | lat | forced | m=0.0 | -0.25 | -0.24 | +1.02 | +1.05 [+0.70, +1.40] | 32.0% | -16.4% | -13.3% | +6.4% | -2.4% | -31.5% |
| tiny | knn30 (smoothed corr., k=30) | b95+shrink | lat | forced | m=0.005 | -0.15 | -0.14 | +1.04 | +1.06 [+0.73, +1.39] | 30.6% | -17.5% | -14.3% | +5.5% | -3.5% | -33.0% |
| tiny | knn30 (smoothed corr., k=30) | b95 | lat | locked (FB) | fixed R101 | +0.00 | +0.00 | +0.00 | +0.00 [+0.00, +0.00] | 0.0% | -44.1% | -40.9% | -14.0% | -30.1% | -56.1% |
| tiny | knn30 (smoothed corr., k=30) | b95+shrink | lat | locked (FB) | fixed R101 | +0.00 | +0.00 | +0.00 | +0.00 [+0.00, +0.00] | 0.0% | -44.1% | -40.9% | -14.0% | -30.1% | -56.1% |
| tiny | knn30 (smoothed corr., k=30) | old | ene | forced | m=0.02 | -0.55 | -1.28 | +0.93 | +0.98 [+0.54, +1.43] | 57.5% | -13.9% | -21.7% | +25.9% | +0.1% | +5.3% |
| tiny | knn30 (smoothed corr., k=30) | old+shrink | ene | forced | m=0.02 | -0.75 | -1.22 | +0.83 | +0.86 [+0.43, +1.29] | 54.5% | -18.5% | -26.3% | +23.3% | -4.5% | +1.4% |
| tiny | knn30 (smoothed corr., k=30) | old | ene | locked (FB) | fixed R101 | +0.00 | +0.00 | +0.00 | +0.00 [+0.00, +0.00] | 0.0% | -56.1% | -63.9% | -14.0% | -42.1% | -44.1% |
| tiny | knn30 (smoothed corr., k=30) | old+shrink | ene | locked (FB) | fixed R101 | +0.00 | +0.00 | +0.00 | +0.00 [+0.00, +0.00] | 0.0% | -56.1% | -63.9% | -14.0% | -42.1% | -44.1% |
| tiny | knn30 (smoothed corr., k=30) | old | lat | locked | m=0.02 | -0.55 | -1.26 | +1.03 | +1.06 [+0.59, +1.50] | 57.5% | +6.8% | +9.9% | +23.2% | +20.8% | -9.7% |
| tiny | knn30 (smoothed corr., k=30) | old+shrink | lat | locked | m=0.02 | -0.90 | -1.37 | +0.74 | +0.78 [+0.34, +1.22] | 54.5% | +2.9% | +6.0% | +20.4% | +16.9% | -14.2% |
| r8w2 | lmargin (log-prob margin vs R101) | b90 | ene | forced | m=0.05 | +0.20 | -0.98 | +1.99 | +2.05 [+1.57, +2.54] | 73.0% | -1.9% | -7.3% | +35.5% | +12.1% | +17.6% |
| r8w2 | lmargin (log-prob margin vs R101) | b90+shrink | ene | forced | m=0.05 | +0.20 | -0.98 | +1.99 | +2.05 [+1.57, +2.54] | 73.0% | -1.9% | -7.3% | +35.5% | +12.1% | +17.6% |
| r8w2 | lmargin (log-prob margin vs R101) | b90 | ene | locked (FB) | fixed R101 | +0.00 | +0.00 | +0.00 | +0.00 [+0.00, +0.00] | 0.0% | -56.1% | -61.5% | -14.0% | -42.1% | -44.1% |
| r8w2 | lmargin (log-prob margin vs R101) | b90+shrink | ene | locked (FB) | fixed R101 | +0.00 | +0.00 | +0.00 | +0.00 [+0.00, +0.00] | 0.0% | -56.1% | -61.5% | -14.0% | -42.1% | -44.1% |
| r8w2 | lmargin (log-prob margin vs R101) | b90 | lat | locked | m=0.05 | +0.15 | -1.33 | +1.61 | +1.68 [+1.17, +2.15] | 73.0% | +19.1% | +18.9% | +33.0% | +33.1% | +1.4% |
| r8w2 | lmargin (log-prob margin vs R101) | b90+shrink | lat | locked | m=0.05 | +0.15 | -1.33 | +1.61 | +1.68 [+1.17, +2.15] | 73.0% | +19.1% | +18.9% | +33.0% | +33.1% | +1.4% |
| r8w2 | lmargin (log-prob margin vs R101) | b95 | ene | forced | m=0.05 | +0.20 | -0.98 | +1.99 | +2.05 [+1.57, +2.54] | 73.0% | -1.9% | -7.3% | +35.5% | +12.1% | +17.6% |
| r8w2 | lmargin (log-prob margin vs R101) | b95+shrink | ene | forced | m=0.05 | +0.20 | -0.98 | +1.99 | +2.05 [+1.57, +2.54] | 73.0% | -1.9% | -7.3% | +35.5% | +12.1% | +17.6% |
| r8w2 | lmargin (log-prob margin vs R101) | b95 | ene | locked (FB) | fixed R101 | +0.00 | +0.00 | +0.00 | +0.00 [+0.00, +0.00] | 0.0% | -56.1% | -61.5% | -14.0% | -42.1% | -44.1% |
| r8w2 | lmargin (log-prob margin vs R101) | b95+shrink | ene | locked (FB) | fixed R101 | +0.00 | +0.00 | +0.00 | +0.00 [+0.00, +0.00] | 0.0% | -56.1% | -61.5% | -14.0% | -42.1% | -44.1% |
| r8w2 | lmargin (log-prob margin vs R101) | b95 | lat | locked | m=0.0 | +0.10 | -0.35 | +2.03 | +2.15 [+1.72, +2.60] | 60.0% | +5.7% | +5.5% | +23.2% | +19.7% | -11.4% |
| r8w2 | lmargin (log-prob margin vs R101) | b95+shrink | lat | locked | m=0.0 | +0.10 | -0.35 | +2.03 | +2.15 [+1.72, +2.60] | 60.0% | +5.7% | +5.5% | +23.2% | +19.7% | -11.4% |
| r8w2 | lmargin (log-prob margin vs R101) | old | ene | forced | m=0.05 | +0.20 | -0.98 | +1.99 | +2.05 [+1.57, +2.54] | 73.0% | -1.9% | -7.3% | +35.5% | +12.1% | +17.6% |
| r8w2 | lmargin (log-prob margin vs R101) | old+shrink | ene | forced | m=0.05 | +0.20 | -0.98 | +1.99 | +2.05 [+1.57, +2.54] | 73.0% | -1.9% | -7.3% | +35.5% | +12.1% | +17.6% |
| r8w2 | lmargin (log-prob margin vs R101) | old | ene | locked (FB) | fixed R101 | +0.00 | +0.00 | +0.00 | +0.00 [+0.00, +0.00] | 0.0% | -56.1% | -61.5% | -14.0% | -42.1% | -44.1% |
| r8w2 | lmargin (log-prob margin vs R101) | old+shrink | ene | locked (FB) | fixed R101 | +0.00 | +0.00 | +0.00 | +0.00 [+0.00, +0.00] | 0.0% | -56.1% | -61.5% | -14.0% | -42.1% | -44.1% |
| r8w2 | lmargin (log-prob margin vs R101) | old | lat | locked | m=0.05 | +0.15 | -1.33 | +1.61 | +1.68 [+1.17, +2.15] | 73.0% | +19.1% | +18.9% | +33.0% | +33.1% | +1.4% |
| r8w2 | lmargin (log-prob margin vs R101) | old+shrink | lat | locked | m=0.05 | +0.15 | -1.33 | +1.61 | +1.68 [+1.17, +2.15] | 73.0% | +19.1% | +18.9% | +33.0% | +33.1% | +1.4% |
| tiny | lmargin (log-prob margin vs R101) | b90 | ene | locked (FB) | fixed R101 | +0.00 | +0.00 | +0.00 | +0.00 [+0.00, +0.00] | 0.0% | -56.1% | -63.9% | -14.0% | -42.1% | -44.1% |
| tiny | lmargin (log-prob margin vs R101) | b90+shrink | ene | locked (FB) | fixed R101 | +0.00 | +0.00 | +0.00 | +0.00 [+0.00, +0.00] | 0.0% | -56.1% | -63.9% | -14.0% | -42.1% | -44.1% |
| tiny | lmargin (log-prob margin vs R101) | b90 | lat | locked (FB) | fixed R101 | +0.00 | +0.00 | +0.00 | +0.00 [+0.00, +0.00] | 0.0% | -44.1% | -40.9% | -14.0% | -30.1% | -56.1% |
| tiny | lmargin (log-prob margin vs R101) | b90+shrink | lat | locked (FB) | fixed R101 | +0.00 | +0.00 | +0.00 | +0.00 [+0.00, +0.00] | 0.0% | -44.1% | -40.9% | -14.0% | -30.1% | -56.1% |
| tiny | lmargin (log-prob margin vs R101) | b95 | ene | locked (FB) | fixed R101 | +0.00 | +0.00 | +0.00 | +0.00 [+0.00, +0.00] | 0.0% | -56.1% | -63.9% | -14.0% | -42.1% | -44.1% |
| tiny | lmargin (log-prob margin vs R101) | b95+shrink | ene | locked (FB) | fixed R101 | +0.00 | +0.00 | +0.00 | +0.00 [+0.00, +0.00] | 0.0% | -56.1% | -63.9% | -14.0% | -42.1% | -44.1% |
| tiny | lmargin (log-prob margin vs R101) | b95 | lat | locked (FB) | fixed R101 | +0.00 | +0.00 | +0.00 | +0.00 [+0.00, +0.00] | 0.0% | -44.1% | -40.9% | -14.0% | -30.1% | -56.1% |
| tiny | lmargin (log-prob margin vs R101) | b95+shrink | lat | locked (FB) | fixed R101 | +0.00 | +0.00 | +0.00 | +0.00 [+0.00, +0.00] | 0.0% | -44.1% | -40.9% | -14.0% | -30.1% | -56.1% |
| tiny | lmargin (log-prob margin vs R101) | old | ene | locked (FB) | fixed R101 | +0.00 | +0.00 | +0.00 | +0.00 [+0.00, +0.00] | 0.0% | -56.1% | -63.9% | -14.0% | -42.1% | -44.1% |
| tiny | lmargin (log-prob margin vs R101) | old+shrink | ene | locked (FB) | fixed R101 | +0.00 | +0.00 | +0.00 | +0.00 [+0.00, +0.00] | 0.0% | -56.1% | -63.9% | -14.0% | -42.1% | -44.1% |
| tiny | lmargin (log-prob margin vs R101) | old | lat | locked (FB) | fixed R101 | +0.00 | +0.00 | +0.00 | +0.00 [+0.00, +0.00] | 0.0% | -44.1% | -40.9% | -14.0% | -30.1% | -56.1% |
| tiny | lmargin (log-prob margin vs R101) | old+shrink | lat | locked (FB) | fixed R101 | +0.00 | +0.00 | +0.00 | +0.00 [+0.00, +0.00] | 0.0% | -44.1% | -40.9% | -14.0% | -30.1% | -56.1% |
| r8w2 | policy exact / factor head | old | ene | locked | lambda=0.03 | -0.65 | -1.15 | +1.86 | +1.92 [+1.45, +2.36] | 69.8% | +15.2% | +9.8% | +36.8% | +29.2% | +26.3% |
| r8w2 | policy exact / factor head | old | lat | locked | lambda=0.05 | -0.50 | -1.36 | +1.64 | +1.72 [+1.26, +2.16] | 73.9% | +26.6% | +26.4% | +36.6% | +40.6% | +8.6% |
| tiny | policy exact / factor head | old | ene | forced | lambda=0.02 | -0.75 | -0.91 | +0.88 | +0.85 [+0.43, +1.24] | 48.1% | -15.8% | -23.5% | +13.2% | -1.8% | -6.3% |
| tiny | policy exact / factor head | old | ene | locked (FB) | fixed R101 | +0.00 | +0.00 | +0.00 | +0.00 [+0.00, +0.00] | 0.0% | -56.1% | -63.9% | -14.0% | -42.1% | -44.1% |
| tiny | policy exact / factor head | old | lat | forced | lambda=0.03 | -0.55 | -0.65 | +1.17 | +1.19 [+0.72, +1.60] | 48.8% | -2.0% | +1.1% | +15.9% | +12.0% | -16.4% |
| tiny | policy exact / factor head | old | lat | locked (FB) | fixed R101 | +0.00 | +0.00 | +0.00 | +0.00 [+0.00, +0.00] | 0.0% | -44.1% | -40.9% | -14.0% | -30.1% | -56.1% |
| r8w2 | policy reinforce / factor head | old | ene | forced | lambda=0.03 | -0.35 | -0.90 | +1.39 | +1.42 [+1.01, +1.86] | 57.8% | -5.2% | -10.6% | +23.1% | +8.8% | +6.7% |
| r8w2 | policy reinforce / factor head | old | ene | locked (FB) | fixed R101 | +0.00 | +0.00 | +0.00 | +0.00 [+0.00, +0.00] | 0.0% | -56.1% | -61.5% | -14.0% | -42.1% | -44.1% |
| r8w2 | policy reinforce / factor head | old | lat | locked | lambda=0.05 | -0.85 | -1.21 | +1.65 | +1.75 [+1.31, +2.21] | 67.8% | +23.5% | +23.3% | +34.0% | +37.5% | +8.8% |
| tiny | policy reinforce / factor head | old | ene | forced | lambda=0.03 | -0.90 | -0.84 | +1.13 | +1.16 [+0.75, +1.55] | 47.2% | -10.2% | -18.0% | +19.4% | +3.8% | +1.9% |
| tiny | policy reinforce / factor head | old | ene | locked (FB) | fixed R101 | +0.00 | +0.00 | +0.00 | +0.00 [+0.00, +0.00] | 0.0% | -56.1% | -63.9% | -14.0% | -42.1% | -44.1% |
| tiny | policy reinforce / factor head | old | lat | forced | lambda=0.03 | -0.05 | -0.51 | +0.67 | +0.71 [+0.32, +1.10] | 40.8% | -19.5% | -16.3% | +4.0% | -5.5% | -36.1% |
| tiny | policy reinforce / factor head | old | lat | locked (FB) | fixed R101 | +0.00 | +0.00 | +0.00 | +0.00 [+0.00, +0.00] | 0.0% | -44.1% | -40.9% | -14.0% | -30.1% | -56.1% |
| r8w2 | policy st / factor head | old | ene | locked | lambda=0.05 | -0.75 | -1.33 | +1.76 | +1.85 [+1.41, +2.25] | 64.5% | +20.9% | +15.6% | +37.3% | +34.9% | +28.5% |
| r8w2 | policy st / factor head | old | lat | locked | lambda=0.05 | -0.35 | -1.50 | +1.45 | +1.53 [+1.06, +1.96] | 72.3% | +25.4% | +25.2% | +35.7% | +39.4% | +8.1% |
| tiny | policy st / factor head | old | ene | forced | lambda=0.03 | -0.90 | -1.23 | +0.84 | +0.84 [+0.43, +1.27] | 52.3% | -8.2% | -15.9% | +18.2% | +5.8% | +0.9% |
| tiny | policy st / factor head | old | ene | locked (FB) | fixed R101 | +0.00 | +0.00 | +0.00 | +0.00 [+0.00, +0.00] | 0.0% | -56.1% | -63.9% | -14.0% | -42.1% | -44.1% |
| tiny | policy st / factor head | old | lat | forced | lambda=0.03 | +0.00 | -0.24 | +0.78 | +0.81 [+0.45, +1.16] | 35.5% | -23.0% | -19.8% | +2.7% | -9.0% | -47.0% |
| tiny | policy st / factor head | old | lat | locked (FB) | fixed R101 | +0.00 | +0.00 | +0.00 | +0.00 [+0.00, +0.00] | 0.0% | -44.1% | -40.9% | -14.0% | -30.1% | -56.1% |
| r8w2 | policy exact / plain head | old | ene | locked | lambda=0.05 | -0.35 | -1.41 | +1.71 | +1.84 [+1.41, +2.26] | 65.1% | +21.7% | +16.3% | +37.8% | +35.7% | +29.2% |
| r8w2 | policy exact / plain head | old | lat | forced | lambda=0.03 | -0.20 | -0.72 | +0.86 | +0.96 [+0.54, +1.37] | 53.2% | -8.2% | -8.4% | +13.5% | +5.8% | -39.8% |
| r8w2 | policy exact / plain head | old | lat | locked (FB) | fixed R101 | +0.00 | +0.00 | +0.00 | +0.00 [+0.00, +0.00] | 0.0% | -44.1% | -44.3% | -14.0% | -30.1% | -56.1% |
| tiny | policy exact / plain head | old | ene | forced | lambda=0.03 | -0.50 | -0.66 | +1.14 | +1.15 [+0.76, +1.56] | 43.4% | -13.6% | -21.3% | +14.5% | +0.4% | -4.1% |
| tiny | policy exact / plain head | old | ene | locked (FB) | fixed R101 | +0.00 | +0.00 | +0.00 | +0.00 [+0.00, +0.00] | 0.0% | -56.1% | -63.9% | -14.0% | -42.1% | -44.1% |
| tiny | policy exact / plain head | old | lat | forced | lambda=0.03 | -0.30 | -0.41 | +0.74 | +0.78 [+0.41, +1.13] | 39.3% | -19.6% | -16.4% | +5.9% | -5.6% | -49.9% |
| tiny | policy exact / plain head | old | lat | locked (FB) | fixed R101 | +0.00 | +0.00 | +0.00 | +0.00 [+0.00, +0.00] | 0.0% | -44.1% | -40.9% | -14.0% | -30.1% | -56.1% |
| r8w2 | policy reinforce / plain head | old | ene | locked | lambda=0.05 | -0.65 | -1.13 | +1.92 | +2.02 [+1.59, +2.45] | 63.8% | +20.0% | +14.7% | +36.8% | +34.0% | +27.7% |
| r8w2 | policy reinforce / plain head | old | lat | forced | lambda=0.03 | -0.35 | -0.51 | +0.80 | +0.96 [+0.57, +1.34] | 44.9% | -16.0% | -16.2% | +8.7% | -2.0% | -48.6% |
| r8w2 | policy reinforce / plain head | old | lat | locked (FB) | fixed R101 | +0.00 | +0.00 | +0.00 | +0.00 [+0.00, +0.00] | 0.0% | -44.1% | -44.3% | -14.0% | -30.1% | -56.1% |
| tiny | policy reinforce / plain head | old | ene | forced | lambda=0.03 | +0.00 | -0.43 | +1.25 | +1.26 [+0.90, +1.64] | 37.0% | -14.9% | -22.7% | +13.5% | -0.9% | -5.4% |
| tiny | policy reinforce / plain head | old | ene | locked (FB) | fixed R101 | +0.00 | +0.00 | +0.00 | +0.00 [+0.00, +0.00] | 0.0% | -56.1% | -63.9% | -14.0% | -42.1% | -44.1% |
| tiny | policy reinforce / plain head | old | lat | forced | lambda=0.03 | +0.45 | -0.05 | +0.68 | +0.71 [+0.37, +1.00] | 25.1% | -28.4% | -25.3% | -1.3% | -14.4% | -52.2% |
| tiny | policy reinforce / plain head | old | lat | locked (FB) | fixed R101 | +0.00 | +0.00 | +0.00 | +0.00 [+0.00, +0.00] | 0.0% | -44.1% | -40.9% | -14.0% | -30.1% | -56.1% |
| r8w2 | policy st / plain head | old | ene | locked | lambda=0.05 | -0.90 | -1.87 | +1.49 | +1.61 [+1.19, +2.01] | 70.2% | +27.9% | +22.5% | +41.9% | +41.9% | +35.0% |
| r8w2 | policy st / plain head | old | lat | forced | lambda=0.03 | +0.15 | -0.12 | +0.83 | +0.87 [+0.53, +1.23] | 32.3% | -23.8% | -24.0% | +2.4% | -9.8% | -50.5% |
| r8w2 | policy st / plain head | old | lat | locked (FB) | fixed R101 | +0.00 | +0.00 | +0.00 | +0.00 [+0.00, +0.00] | 0.0% | -44.1% | -44.3% | -14.0% | -30.1% | -56.1% |
| tiny | policy st / plain head | old | ene | forced | lambda=0.03 | +0.05 | -0.08 | +0.93 | +0.93 [+0.61, +1.23] | 23.2% | -33.4% | -41.1% | +2.7% | -19.4% | -22.1% |
| tiny | policy st / plain head | old | ene | locked (FB) | fixed R101 | +0.00 | +0.00 | +0.00 | +0.00 [+0.00, +0.00] | 0.0% | -56.1% | -63.9% | -14.0% | -42.1% | -44.1% |
| tiny | policy st / plain head | old | lat | forced | lambda=0.03 | -0.20 | -0.31 | +0.70 | +0.73 [+0.37, +1.05] | 34.7% | -22.5% | -19.3% | +3.5% | -8.5% | -50.7% |
| tiny | policy st / plain head | old | lat | locked (FB) | fixed R101 | +0.00 | +0.00 | +0.00 | +0.00 [+0.00, +0.00] | 0.0% | -44.1% | -40.9% | -14.0% | -30.1% | -56.1% |
| r8w2 | prob (true-class prob.) | b90 | ene | locked (FB) | fixed R101 | +0.00 | +0.00 | +0.00 | +0.00 [+0.00, +0.00] | 0.0% | -56.1% | -61.5% | -14.0% | -42.1% | -44.1% |
| r8w2 | prob (true-class prob.) | b90+shrink | ene | locked (FB) | fixed R101 | +0.00 | +0.00 | +0.00 | +0.00 [+0.00, +0.00] | 0.0% | -56.1% | -61.5% | -14.0% | -42.1% | -44.1% |
| r8w2 | prob (true-class prob.) | b90 | lat | locked (FB) | fixed R101 | +0.00 | +0.00 | +0.00 | +0.00 [+0.00, +0.00] | 0.0% | -44.1% | -44.3% | -14.0% | -30.1% | -56.1% |
| r8w2 | prob (true-class prob.) | b90+shrink | lat | locked (FB) | fixed R101 | +0.00 | +0.00 | +0.00 | +0.00 [+0.00, +0.00] | 0.0% | -44.1% | -44.3% | -14.0% | -30.1% | -56.1% |
| r8w2 | prob (true-class prob.) | b95 | ene | locked (FB) | fixed R101 | +0.00 | +0.00 | +0.00 | +0.00 [+0.00, +0.00] | 0.0% | -56.1% | -61.5% | -14.0% | -42.1% | -44.1% |
| r8w2 | prob (true-class prob.) | b95+shrink | ene | locked (FB) | fixed R101 | +0.00 | +0.00 | +0.00 | +0.00 [+0.00, +0.00] | 0.0% | -56.1% | -61.5% | -14.0% | -42.1% | -44.1% |
| r8w2 | prob (true-class prob.) | b95 | lat | locked (FB) | fixed R101 | +0.00 | +0.00 | +0.00 | +0.00 [+0.00, +0.00] | 0.0% | -44.1% | -44.3% | -14.0% | -30.1% | -56.1% |
| r8w2 | prob (true-class prob.) | b95+shrink | lat | locked (FB) | fixed R101 | +0.00 | +0.00 | +0.00 | +0.00 [+0.00, +0.00] | 0.0% | -44.1% | -44.3% | -14.0% | -30.1% | -56.1% |
| r8w2 | prob (true-class prob.) | old | ene | locked (FB) | fixed R101 | +0.00 | +0.00 | +0.00 | +0.00 [+0.00, +0.00] | 0.0% | -56.1% | -61.5% | -14.0% | -42.1% | -44.1% |
| r8w2 | prob (true-class prob.) | old+shrink | ene | locked (FB) | fixed R101 | +0.00 | +0.00 | +0.00 | +0.00 [+0.00, +0.00] | 0.0% | -56.1% | -61.5% | -14.0% | -42.1% | -44.1% |
| r8w2 | prob (true-class prob.) | old | lat | locked (FB) | fixed R101 | +0.00 | +0.00 | +0.00 | +0.00 [+0.00, +0.00] | 0.0% | -44.1% | -44.3% | -14.0% | -30.1% | -56.1% |
| r8w2 | prob (true-class prob.) | old+shrink | lat | locked | m=0.0 | -0.90 | -2.08 | +1.21 | +1.27 [+0.77, +1.75] | 82.6% | +24.5% | +24.3% | +38.6% | +38.5% | +3.7% |
| tiny | prob (true-class prob.) | b90 | ene | locked (FB) | fixed R101 | +0.00 | +0.00 | +0.00 | +0.00 [+0.00, +0.00] | 0.0% | -56.1% | -63.9% | -14.0% | -42.1% | -44.1% |
| tiny | prob (true-class prob.) | b90+shrink | ene | locked (FB) | fixed R101 | +0.00 | +0.00 | +0.00 | +0.00 [+0.00, +0.00] | 0.0% | -56.1% | -63.9% | -14.0% | -42.1% | -44.1% |
| tiny | prob (true-class prob.) | b90 | lat | locked (FB) | fixed R101 | +0.00 | +0.00 | +0.00 | +0.00 [+0.00, +0.00] | 0.0% | -44.1% | -40.9% | -14.0% | -30.1% | -56.1% |
| tiny | prob (true-class prob.) | b90+shrink | lat | locked (FB) | fixed R101 | +0.00 | +0.00 | +0.00 | +0.00 [+0.00, +0.00] | 0.0% | -44.1% | -40.9% | -14.0% | -30.1% | -56.1% |
| tiny | prob (true-class prob.) | b95 | ene | locked (FB) | fixed R101 | +0.00 | +0.00 | +0.00 | +0.00 [+0.00, +0.00] | 0.0% | -56.1% | -63.9% | -14.0% | -42.1% | -44.1% |
| tiny | prob (true-class prob.) | b95+shrink | ene | locked (FB) | fixed R101 | +0.00 | +0.00 | +0.00 | +0.00 [+0.00, +0.00] | 0.0% | -56.1% | -63.9% | -14.0% | -42.1% | -44.1% |
| tiny | prob (true-class prob.) | b95 | lat | locked (FB) | fixed R101 | +0.00 | +0.00 | +0.00 | +0.00 [+0.00, +0.00] | 0.0% | -44.1% | -40.9% | -14.0% | -30.1% | -56.1% |
| tiny | prob (true-class prob.) | b95+shrink | lat | locked (FB) | fixed R101 | +0.00 | +0.00 | +0.00 | +0.00 [+0.00, +0.00] | 0.0% | -44.1% | -40.9% | -14.0% | -30.1% | -56.1% |
| tiny | prob (true-class prob.) | old | ene | locked (FB) | fixed R101 | +0.00 | +0.00 | +0.00 | +0.00 [+0.00, +0.00] | 0.0% | -56.1% | -63.9% | -14.0% | -42.1% | -44.1% |
| tiny | prob (true-class prob.) | old+shrink | ene | locked (FB) | fixed R101 | +0.00 | +0.00 | +0.00 | +0.00 [+0.00, +0.00] | 0.0% | -56.1% | -63.9% | -14.0% | -42.1% | -44.1% |
| tiny | prob (true-class prob.) | old | lat | locked (FB) | fixed R101 | +0.00 | +0.00 | +0.00 | +0.00 [+0.00, +0.00] | 0.0% | -44.1% | -40.9% | -14.0% | -30.1% | -56.1% |
| tiny | prob (true-class prob.) | old+shrink | lat | locked (FB) | fixed R101 | +0.00 | +0.00 | +0.00 | +0.00 [+0.00, +0.00] | 0.0% | -44.1% | -40.9% | -14.0% | -30.1% | -56.1% |

## Appendix: diagnostics (AUROC / Brier; not a result) (router_calibration 2k; seeds 42/43/44)

AUROC = mean over the eight non-R101 models of AUROC(score, correct); Brier = mean squared error of the score against correctness (only meaningful for bin / knn heads; for prob the score is a true-class probability); MSE = against the head's own target.

| bb | head | AUROC (seeds) | Brier vs correctness | MSE vs own target | shrink slope lambda (mean over models, seeds) |
|---|---|---|---|---|---|
| r8w2 | bin | 0.754 / 0.756 / 0.753 | 0.1417 / 0.1416 / 0.1422 | 0.1417 / 0.1416 / 0.1422 | 0.87 / 0.89 / 0.90 |
| r8w2 | prob | 0.755 / 0.756 / 0.754 | 0.1430 / 0.1441 / 0.1440 | 0.1027 / 0.1027 / 0.1029 | 0.87 / 0.90 / 0.90 |
| r8w2 | lmargin | 0.691 / 0.696 / 0.700 | - | 1.9830 / 1.9811 / 1.9772 | 1.00 / 1.00 / 0.98 |
| r8w2 | knn10 | 0.752 / 0.754 / 0.751 | 0.1429 / 0.1427 / 0.1429 | 0.1429 / 0.1427 / 0.1429 | 0.79 / 0.82 / 0.82 |
| r8w2 | knn30 | 0.753 / 0.754 / 0.752 | 0.1421 / 0.1423 / 0.1424 | 0.1421 / 0.1423 / 0.1424 | 0.80 / 0.84 / 0.84 |
| tiny | bin | 0.653 / 0.653 / 0.650 | 0.1547 / 0.1546 / 0.1549 | 0.1547 / 0.1546 / 0.1549 | 0.77 / 0.77 / 0.75 |
| tiny | prob | 0.656 / 0.658 / 0.654 | 0.1560 / 0.1567 / 0.1562 | 0.1190 / 0.1186 / 0.1189 | 0.86 / 0.82 / 0.80 |
| tiny | lmargin | 0.599 / 0.612 / 0.602 | - | 2.0349 / 2.0303 / 2.0349 | 0.99 / 0.98 / 0.98 |
| tiny | knn10 | 0.645 / 0.649 / 0.646 | 0.1561 / 0.1552 / 0.1555 | 0.1561 / 0.1552 / 0.1555 | 0.75 / 0.70 / 0.70 |
| tiny | knn30 | 0.648 / 0.653 / 0.649 | 0.1555 / 0.1547 / 0.1552 | 0.1555 / 0.1547 / 0.1552 | 0.74 / 0.75 / 0.75 |

Cross-fit operating points used to choose the lambda grid of Experiment 3 (exact-expectation policy, 5-fold on dev 8k, seed 42): OOF gap vs R101 (pp) / share leaving R101.

- r8w2 latency plain: 0.005: +0.04/19%, 0.01: -0.12/30%, 0.02: -0.02/46%, 0.03: -0.28/53%, 0.05: -1.85/77%, 0.07: -3.85/91%, 0.1: -5.17/99%, 0.15: -5.60/100%, 0.2: -5.60/100%, 0.3: -5.60/100%, 0.5: -5.60/100% -> grid [0.005, 0.01, 0.02, 0.03]
- r8w2 latency factor: 0.005: +0.00/23%, 0.01: +0.08/19%, 0.02: -0.45/41%, 0.03: -0.76/57%, 0.05: -1.54/73%, 0.07: -2.96/86%, 0.1: -4.74/97%, 0.15: -5.27/100%, 0.2: -5.53/100%, 0.3: -5.60/100%, 0.5: -5.60/100% -> grid [0.005, 0.01, 0.02, 0.03, 0.05]
- r8w2 energy plain: 0.005: +0.05/22%, 0.01: -0.08/21%, 0.02: -0.44/34%, 0.03: -1.34/56%, 0.05: -1.49/66%, 0.07: -2.91/80%, 0.1: -4.89/94%, 0.15: -5.60/100%, 0.2: -5.60/100%, 0.3: -5.60/100%, 0.5: -5.60/100% -> grid [0.005, 0.01, 0.02, 0.03, 0.05]
- r8w2 energy factor: 0.005: +0.10/19%, 0.01: -0.28/30%, 0.02: -0.31/35%, 0.03: -0.50/47%, 0.05: -1.65/66%, 0.07: -3.51/83%, 0.1: -5.27/99%, 0.15: -5.60/100%, 0.2: -5.60/100%, 0.3: -5.60/100%, 0.5: -5.60/100% -> grid [0.005, 0.01, 0.02, 0.03, 0.05]
- tiny latency plain: 0.005: +0.05/20%, 0.01: +0.00/22%, 0.02: +0.06/29%, 0.03: -0.55/41%, 0.05: -2.10/68%, 0.07: -4.71/99%, 0.1: -5.23/100%, 0.15: -5.63/100%, 0.2: -5.60/100%, 0.3: -5.60/100%, 0.5: -5.60/100% -> grid [0.005, 0.01, 0.02, 0.03]
- tiny latency factor: 0.005: +0.14/24%, 0.01: +0.06/26%, 0.02: -0.34/32%, 0.03: -0.66/40%, 0.05: -2.80/74%, 0.07: -4.77/95%, 0.1: -5.61/100%, 0.15: -5.55/100%, 0.2: -5.56/100%, 0.3: -5.61/100%, 0.5: -5.60/100% -> grid [0.005, 0.01, 0.02, 0.03]
- tiny energy plain: 0.005: +0.11/17%, 0.01: -0.25/19%, 0.02: -0.36/30%, 0.03: -0.85/41%, 0.05: -2.09/61%, 0.07: -3.95/84%, 0.1: -5.34/98%, 0.15: -5.60/100%, 0.2: -5.60/100%, 0.3: -5.60/100%, 0.5: -5.60/100% -> grid [0.005, 0.01, 0.02, 0.03]
- tiny energy factor: 0.005: +0.16/24%, 0.01: +0.22/28%, 0.02: -0.55/37%, 0.03: -1.09/45%, 0.05: -2.39/73%, 0.07: -5.34/100%, 0.1: -5.43/99%, 0.15: -5.63/100%, 0.2: -5.63/100%, 0.3: -5.60/100%, 0.5: -5.60/100% -> grid [0.005, 0.01, 0.02, 0.03]

