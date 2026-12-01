# Cluster routers (Design A / B) on the PC: calibration locks and test follow-up

PC (RTX 2060) cost model (predicted, not timed). Heads trained on development 8k (15% held out for early stopping); policies locked on router_calibration 2k (cheapest within 1 pp of ResNet101, fixed classifiers compete, fallback reported as fallback); test 10k is a follow-up comparison (seen before). Only accuracy, latency and energy are reported.

## Summary

Verdict: none of the four cluster routers is a usable win. They usually lock as routed only for one-model-per-request
at B16-B128, but on test they lose 0.3-1.2 pp (36 of 100 routed locks miss the 1 pp budget). Their predicted 10-35%
saving does not show up in the real PC serving loop, and where the cascade routes (B64/B128) it is both more accurate
and cheaper. This matches step 1 (oracle.md): even perfect class membership could not beat the cascade.

- Heads (dev 8k, early stopping on 15%):
  - ResNet8x2 cluster accuracy on calibration: superclass20 69%, kmeans-acc20 55%, spectral-conf10 82%.
  - TinyCNN: 50%, 35% and 63%.
  - Design B membership heads were trained for delta 0/0.02/0.05; each model's good set has 10-65 classes.
- Calibration locks: 264 router locks (12 heads x 2 families x B x 2 objectives). 103 routed and 161 fell back to fixed R101.
  - B8 latency: every router lock falls back. B1 locks are per image.
  - Three routed 'sub' locks (B16/B64/B128 energy, t close to 1) send under 1% of images away. Their "saving" is a
    cost-table artifact (an R101 sub-call is costed below a fixed R101 call) and is not a routing gain.
- Test follow-up (100 routed locks that send more than 1% away):
  - Test gaps run from -0.25 to -2.2 pp; 64 stay within -1 pp.
  - Predicted savings: B16-B128 one-model-per-request about 5-36%, B1 0-20%, B8 1-14%.
  - Over a difficulty-matched shuffle, the one-model-per-request locks add about 0 pp (CIs include 0) at B16-B128.
    Only the per-image B1/B128 locks add +0.5 to +1.6 pp, and they lose 0.8-2.2 pp vs R101.
  - Lift over a same-share random mix of models is under 0.3 pp in 80 of 100 locks.
- Versus the cascade:
  - At matched share on test, the MNv3-L->R101 cascade is +0.05 to +2.0 pp. That is 0 to 4.2 pp more accurate (never less) than the
    cluster router in each routed lock. Its predicted cost is worse at B8-B32 (sub-batch overhead) and better at B64/B128.
  - The ResNet8x2 pairwise split (pv-sub2) at matched share is -1.2 to +0.3 pp and likewise more accurate than the
    cluster routers at B8-B128.
- PC timing (real serving loop; 38 locks were non-fallback and cheaper than the cascade lock on calibration, at B16
  energy and B32/B64; one arm per objective and backbone was timed, 3 repeats, ~2k test images):
  - B16: -4% / -1% latency and -1% / +11% energy vs R101.
  - B32: -6% latency and +1 to +7% energy.
  - B64: -1% / +2% latency and +11% / +15% energy.
  - On the same images the cluster routers lose 0.15-2.2 pp accuracy vs R101 (0.15-0.3 at B16, 1.5-2.2 at B32, 0.9-1.3 at B64).
  - The routers' extra first stage cancels the predicted latency saving. Laptop NVML energy is noisy (about +-6 pp).
  - The B64 cascade locks on the same loop give +20% / +29% latency and +27% / +23% energy at +0.8 / +2.0 pp served accuracy.
  - The B16 cascade lock (escalate 5%) saves 45% energy but is 45% slower and misses the budget on test (-1.27 pp).

Files: pc_tests/cluster_routers.py (heads, calibrate, test, report), pc_tests/cluster_timing.py (PC timing),
calibration/lock.json, test/test_rows.json, timing/timing.jsonl + timing_summary.json, heads/*.pt.
The score files (scores/*.npz) and calibration/grid.json are kept locally only (size).

## PC timing (RTX 2060, real serving loop, median of 3 repeats, first ~2048 test images per B)

| B | arm | latency ms/request [range] | latency saving vs R101 | energy mJ/image | energy saving vs R101 | served accuracy | offline mismatches |
|---|---|---|---|---|---|---|---|
| 16 | fixed ResNet101 | 23.12 [21.67, 24.10] | +0.0% | 107.3 | +0.0% | 83.01% | - |
| 16 | cascade lock (cascade escalate=0.05) | 33.60 [32.98, 33.68] | -45.3% | 58.9 | +45.1% | 83.15% | - |
| 16 | r8w2/A-spectral-conf10 batch delta=0.025 | 24.05 [23.61, 25.97] | -4.0% | 107.9 | -0.6% | 82.86% | 0 |
| 16 | tiny/A-superclass20 batch delta=0.025 | 23.42 [22.31, 24.99] | -1.3% | 95.2 | +11.3% | 82.71% | 2 |
| 32 | fixed ResNet101 | 24.96 [24.71, 27.16] | +0.0% | 42.5 | +0.0% | 84.03% | - |
| 32 | r8w2/A-superclass20 batch delta=0.025 | 26.42 [26.04, 26.99] | -5.9% | 39.8 | +6.3% | 82.08% | 2 |
| 32 | r8w2/B-d0.0 batch t=0.37 | 26.50 [25.36, 27.05] | -6.2% | 42.2 | +0.8% | 81.79% | 1 |
| 32 | tiny/B-d0.05 batch t=0.66 | 26.35 [26.11, 27.87] | -5.6% | 39.4 | +7.2% | 82.57% | 3 |
| 64 | fixed ResNet101 | 49.88 [46.73, 54.01] | +0.0% | 39.9 | +0.0% | 84.77% | - |
| 64 | cascade lock (cascade escalate=0.15) | 40.01 [37.06, 45.73] | +19.8% | 29.0 | +27.2% | 85.60% | - |
| 64 | cascade lock (cascade escalate=0.4) | 35.28 [35.13, 38.30] | +29.3% | 30.6 | +23.2% | 86.72% | - |
| 64 | r8w2/A-kmeans-acc20 batch delta=0.025 | 50.22 [49.51, 54.33] | -0.7% | 35.7 | +10.6% | 83.84% | 0 |
| 64 | tiny/B-d0.02 batch t=0.42 | 48.99 [48.89, 53.66] | +1.8% | 33.7 | +15.4% | 83.45% | 0 |

## Heads

| backbone | head | detail |
|---|---|---|
| r8w2 | B good sets d=0 | good classes per model: R18 25, R34 26, R50 31, MNv3-S 10, MNv3-L 34, EffB0 35, Shuf 12; best epoch 36 |
| r8w2 | B good sets d=0.02 | good classes per model: R18 32, R34 33, R50 37, MNv3-S 10, MNv3-L 41, EffB0 39, Shuf 17; best epoch 38 |
| r8w2 | B good sets d=0.05 | good classes per model: R18 53, R34 58, R50 59, MNv3-S 22, MNv3-L 65, EffB0 60, Shuf 35; best epoch 35 |
| r8w2 | A superclass20 | K=20, cluster accuracy on calibration 69.3%; best epoch 41 |
| r8w2 | A kmeans-acc20 | K=20, cluster accuracy on calibration 55.4%; best epoch 42 |
| r8w2 | A spectral-conf10 | K=10, cluster accuracy on calibration 81.8%; best epoch 41 |
| tiny | B good sets d=0 | good classes per model: R18 25, R34 26, R50 31, MNv3-S 10, MNv3-L 34, EffB0 35, Shuf 12; best epoch 55 |
| tiny | B good sets d=0.02 | good classes per model: R18 32, R34 33, R50 37, MNv3-S 10, MNv3-L 41, EffB0 39, Shuf 17; best epoch 77 |
| tiny | B good sets d=0.05 | good classes per model: R18 53, R34 58, R50 59, MNv3-S 22, MNv3-L 65, EffB0 60, Shuf 35; best epoch 45 |
| tiny | A superclass20 | K=20, cluster accuracy on calibration 49.6%; best epoch 83 |
| tiny | A kmeans-acc20 | K=20, cluster accuracy on calibration 34.6%; best epoch 83 |
| tiny | A spectral-conf10 | K=10, cluster accuracy on calibration 63.0%; best epoch 85 |

## Calibration locks and test follow-up

Status: 'routed' = a router setting won the lock; 'fallback -> X' = fixed classifier X won (the router row shown underneath as 'forced' is the cheapest routed setting inside the budget, evaluated anyway). Savings are predicted vs fixed ResNet101 at the same B. 'shuffle' = routed - difficulty-matched shuffle control (pp, test).

| B | objective | router | family | status | cal gap / saving | test gap [95% CI] | leave R101 | models | test saving | shuffle added [CI] | lift vs same-share random mix | cascade @ matched share: gap / saving | pv-sub2 @ matched: gap / saving |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | energy | cascade MNv3-L->R101 | cascade (cascade escalate=0.05) | routed | -1.00 / +55.2% | -1.27 [-2.03, -0.51] | 94.9% | MNv3-L 95%, R101 5% | +55.9% | +1.65 [+1.36, +1.91] | +1.50 | - | - |
| 1 | energy | r8w2 A kmeans-acc20 | sub (delta=0.035) | forced | -0.95 / -30.1% | -1.13 [-1.69, -0.60] | 56.0% | R101 44%, R18 29%, MNv3-L 25%, R50 1% | -31.3% | +1.08 [+0.64, +1.57] | +1.05 | +1.48 / +1.0% | -0.39 / -63.6% |
| 1 | energy | r8w2 A kmeans-acc20 | sub | fallback -> R101 | +0.00 / +0.0% | +0.00 [+0.00, +0.00] | 0.0% | R101 100% | +0.0% | - | - | - | - |
| 1 | energy | r8w2 A spectral-conf10 | sub (delta=0.025) | forced | -0.50 / -47.6% | -0.55 [-0.99, -0.12] | 34.6% | R101 65%, MNv3-L 18%, R18 16% | -48.7% | +0.81 [+0.45, +1.19] | +0.77 | +0.59 / -29.7% | +0.06 / -67.0% |
| 1 | energy | r8w2 A spectral-conf10 | sub | fallback -> R101 | +0.00 / +0.0% | +0.00 [+0.00, +0.00] | 0.0% | R101 100% | +0.0% | - | - | - | - |
| 1 | energy | r8w2 A superclass20 | sub (delta=0.025) | forced | -0.80 / -43.5% | -0.57 [-1.04, -0.06] | 48.6% | R101 51%, MNv3-L 29%, R18 17%, EffB0 2% | -44.7% | +1.28 [+0.88, +1.68] | +1.18 | +1.13 / -8.8% | -0.30 / -64.7% |
| 1 | energy | r8w2 A superclass20 | sub | fallback -> R101 | +0.00 / +0.0% | +0.00 [+0.00, +0.00] | 0.0% | R101 100% | +0.0% | - | - | - | - |
| 1 | energy | r8w2 B good sets d=0 | sub (t=0.4) | forced | -1.00 / -35.0% | -1.19 [-1.72, -0.64] | 49.5% | R101 50%, R18 24%, MNv3-L 16%, EffB0 5%, R50 3% | -34.7% | +0.84 [+0.37, +1.25] | +0.79 | +1.22 / -7.4% | -0.29 / -64.6% |
| 1 | energy | r8w2 B good sets d=0 | sub | fallback -> R101 | +0.00 / +0.0% | +0.00 [+0.00, +0.00] | 0.0% | R101 100% | +0.0% | - | - | - | - |
| 1 | energy | r8w2 B good sets d=0.02 | sub (t=0.53) | forced | -1.00 / -34.2% | -0.77 [-1.30, -0.27] | 48.7% | R101 51%, R18 24%, MNv3-L 14%, R50 3%, R34 3%, EffB0 3%, Shuf 2% | -33.7% | +1.33 [+0.88, +1.78] | +1.27 | +1.13 / -8.7% | -0.30 / -64.7% |
| 1 | energy | r8w2 B good sets d=0.02 | sub | fallback -> R101 | +0.00 / +0.0% | +0.00 [+0.00, +0.00] | 0.0% | R101 100% | +0.0% | - | - | - | - |
| 1 | energy | r8w2 B good sets d=0.05 | sub (t=0.87) | forced | -0.95 / -33.7% | -0.30 [-0.76, +0.18] | 46.3% | R101 54%, R18 25%, MNv3-L 12%, R50 4%, R34 3%, EffB0 2% | -34.0% | +1.65 [+1.26, +2.04] | +1.60 | +0.96 / -12.9% | -0.20 / -65.1% |
| 1 | energy | r8w2 B good sets d=0.05 | sub | fallback -> R101 | +0.00 / +0.0% | +0.00 [+0.00, +0.00] | 0.0% | R101 100% | +0.0% | - | - | - | - |
| 1 | energy | tiny A kmeans-acc20 | sub (delta=0.02) | forced | -0.65 / -41.3% | -0.42 [-0.84, +0.01] | 32.3% | R101 68%, MNv3-L 18%, R18 13% | -40.8% | +0.83 [+0.47, +1.20] | +0.78 | +0.54 / -32.4% | +0.12 / -67.3% |
| 1 | energy | tiny A kmeans-acc20 | sub | fallback -> R101 | +0.00 / +0.0% | +0.00 [+0.00, +0.00] | 0.0% | R101 100% | +0.0% | - | - | - | - |
| 1 | energy | tiny A spectral-conf10 | sub (delta=0.025) | forced | -0.75 / -39.9% | -0.32 [-0.78, +0.11] | 33.3% | R101 67%, MNv3-L 18%, R18 14% | -40.0% | +0.97 [+0.61, +1.33] | +0.92 | +0.55 / -31.3% | +0.12 / -67.2% |
| 1 | energy | tiny A spectral-conf10 | sub | fallback -> R101 | +0.00 / +0.0% | +0.00 [+0.00, +0.00] | 0.0% | R101 100% | +0.0% | - | - | - | - |
| 1 | energy | tiny A superclass20 | sub (delta=0.02) | forced | -0.75 / -42.3% | -0.36 [-0.74, +0.05] | 33.3% | R101 67%, MNv3-L 20%, R18 12%, EffB0 1% | -42.0% | +0.93 [+0.57, +1.29] | +0.85 | +0.55 / -31.2% | +0.12 / -67.2% |
| 1 | energy | tiny A superclass20 | sub | fallback -> R101 | +0.00 / +0.0% | +0.00 [+0.00, +0.00] | 0.0% | R101 100% | +0.0% | - | - | - | - |
| 1 | energy | tiny B good sets d=0 | sub (t=0.42) | forced | -0.90 / -33.5% | -0.90 [-1.41, -0.38] | 41.8% | R101 58%, MNv3-L 16%, R18 16%, EffB0 5%, R50 3% | -33.2% | +0.70 [+0.30, +1.13] | +0.69 | +0.84 / -19.0% | +0.02 / -65.9% |
| 1 | energy | tiny B good sets d=0 | sub | fallback -> R101 | +0.00 / +0.0% | +0.00 [+0.00, +0.00] | 0.0% | R101 100% | +0.0% | - | - | - | - |
| 1 | energy | tiny B good sets d=0.02 | sub (t=0.53) | forced | -0.90 / -31.1% | -0.70 [-1.20, -0.22] | 40.1% | R101 60%, R18 19%, MNv3-L 13%, EffB0 3%, R50 2%, R34 2% | -30.6% | +0.95 [+0.54, +1.37] | +0.94 | +0.74 / -22.0% | -0.01 / -66.1% |
| 1 | energy | tiny B good sets d=0.02 | sub | fallback -> R101 | +0.00 / +0.0% | +0.00 [+0.00, +0.00] | 0.0% | R101 100% | +0.0% | - | - | - | - |
| 1 | energy | tiny B good sets d=0.05 | sub (t=0.77) | forced | -0.95 / -31.5% | -0.45 [-0.87, -0.04] | 38.1% | R101 62%, R18 20%, MNv3-L 12%, R50 2%, R34 2%, EffB0 1% | -31.2% | +1.10 [+0.72, +1.46] | +1.09 | +0.69 / -24.9% | +0.03 / -66.4% |
| 1 | energy | tiny B good sets d=0.05 | sub | fallback -> R101 | +0.00 / +0.0% | +0.00 [+0.00, +0.00] | 0.0% | R101 100% | +0.0% | - | - | - | - |
| 1 | latency | cascade MNv3-L->R101 | cascade (cascade escalate=0.05) | routed | -1.00 / +38.4% | -1.27 [-1.98, -0.55] | 94.9% | MNv3-L 95%, R101 5% | +39.0% | +1.65 [+1.38, +1.94] | +1.50 | - | - |
| 1 | latency | r8w2 A kmeans-acc20 | sub (delta=0.035) | routed | -0.50 / +7.0% | -1.28 [-1.85, -0.71] | 56.0% | R101 44%, R18 29%, MNv3-L 13%, R50 7%, R34 6% | +6.7% | +1.02 [+0.55, +1.43] | +0.99 | +1.48 / -11.3% | -0.39 / -10.9% |
| 1 | latency | r8w2 A spectral-conf10 | sub (delta=0.035) | routed | -0.80 / +6.3% | -1.78 [-2.41, -1.20] | 61.1% | R101 39%, R18 18%, R34 17%, MNv3-L 16%, R50 10% | +6.0% | +0.55 [+0.06, +1.03] | +0.57 | +1.68 / -5.3% | -0.44 / -7.6% |
| 1 | latency | r8w2 A superclass20 | sub (delta=0.025) | forced | -0.90 / -3.5% | -0.78 [-1.28, -0.26] | 48.6% | R101 51%, MNv3-L 19%, R18 17%, R34 8%, R50 3%, EffB0 2% | -4.4% | +1.15 [+0.69, +1.57] | +1.07 | +1.13 / -20.3% | -0.30 / -15.4% |
| 1 | latency | r8w2 A superclass20 | sub | fallback -> R101 | +0.00 / +0.0% | +0.00 [+0.00, +0.00] | 0.0% | R101 100% | +0.0% | - | - | - | - |
| 1 | latency | r8w2 B good sets d=0 | sub (t=0.37) | routed | -1.00 / +2.4% | -1.53 [-2.10, -0.97] | 52.0% | R101 48%, R18 25%, R34 8%, R50 7%, MNv3-L 6%, EffB0 5% | +2.3% | +0.67 [+0.22, +1.08] | +0.64 | +1.30 / -15.7% | -0.29 / -13.3% |
| 1 | latency | r8w2 B good sets d=0.02 | sub (t=0.53) | forced | -1.00 / -0.2% | -0.87 [-1.37, -0.33] | 48.7% | R101 51%, R18 24%, R34 9%, MNv3-L 8%, R50 5%, EffB0 3% | -0.5% | +1.22 [+0.77, +1.66] | +1.17 | +1.13 / -20.2% | -0.30 / -15.4% |
| 1 | latency | r8w2 B good sets d=0.02 | sub | fallback -> R101 | +0.00 / +0.0% | +0.00 [+0.00, +0.00] | 0.0% | R101 100% | +0.0% | - | - | - | - |
| 1 | latency | r8w2 B good sets d=0.05 | sub (t=0.8) | routed | -1.00 / +8.9% | -0.83 [-1.35, -0.28] | 55.9% | R101 44%, R18 31%, R34 9%, R50 7%, MNv3-L 7%, EffB0 2% | +7.8% | +1.55 [+1.13, +2.00] | +1.53 | +1.48 / -11.3% | -0.39 / -11.0% |
| 1 | latency | tiny A kmeans-acc20 | sub (delta=0.03) | forced | -1.00 / -1.8% | -0.78 [-1.31, -0.29] | 47.0% | R101 53%, R18 19%, MNv3-L 14%, R50 9%, R34 5% | -1.7% | +1.06 [+0.64, +1.47] | +1.02 | +0.99 / -22.8% | -0.23 / -16.5% |
| 1 | latency | tiny A kmeans-acc20 | sub | fallback -> R101 | +0.00 / +0.0% | +0.00 [+0.00, +0.00] | 0.0% | R101 100% | +0.0% | - | - | - | - |
| 1 | latency | tiny A spectral-conf10 | sub (delta=0.04) | routed | -0.95 / +19.3% | -2.16 [-2.87, -1.53] | 75.0% | R50 26%, R101 25%, R18 20%, MNv3-L 15%, R34 14% | +19.9% | +0.62 [+0.15, +1.07] | +0.62 | +2.00 / +13.1% | -1.22 / +2.0% |
| 1 | latency | tiny A superclass20 | sub (delta=0.02) | forced | -0.80 / -15.2% | -0.50 [-0.91, -0.11] | 33.3% | R101 67%, MNv3-L 13%, R18 12%, R34 6%, R50 2%, EffB0 1% | -14.7% | +0.85 [+0.49, +1.24] | +0.77 | +0.55 / -40.8% | +0.12 / -25.2% |
| 1 | latency | tiny A superclass20 | sub | fallback -> R101 | +0.00 / +0.0% | +0.00 [+0.00, +0.00] | 0.0% | R101 100% | +0.0% | - | - | - | - |
| 1 | latency | tiny B good sets d=0 | sub (t=0.55) | forced | -0.95 / -20.7% | -0.33 [-0.74, +0.08] | 26.1% | R101 74%, R18 8%, R34 6%, R50 5%, EffB0 4%, MNv3-L 4% | -20.9% | +0.71 [+0.38, +1.06] | +0.69 | +0.39 / -48.8% | +0.13 / -29.9% |
| 1 | latency | tiny B good sets d=0 | sub | fallback -> R101 | +0.00 / +0.0% | +0.00 [+0.00, +0.00] | 0.0% | R101 100% | +0.0% | - | - | - | - |
| 1 | latency | tiny B good sets d=0.02 | sub (t=0.53) | forced | -1.00 / -6.9% | -0.80 [-1.29, -0.34] | 40.1% | R101 60%, R18 19%, MNv3-L 6%, R34 6%, R50 5%, EffB0 3% | -6.4% | +0.87 [+0.45, +1.28] | +0.86 | +0.74 / -32.3% | -0.01 / -21.0% |
| 1 | latency | tiny B good sets d=0.02 | sub | fallback -> R101 | +0.00 / +0.0% | +0.00 [+0.00, +0.00] | 0.0% | R101 100% | +0.0% | - | - | - | - |
| 1 | latency | tiny B good sets d=0.05 | sub (t=0.72) | routed | -0.95 / +0.3% | -1.13 [-1.65, -0.59] | 47.4% | R101 53%, R18 24%, MNv3-L 8%, R34 7%, R50 7%, EffB0 1% | +1.0% | +0.81 [+0.36, +1.19] | +0.81 | +1.04 / -22.2% | -0.24 / -16.3% |
| 8 | energy | cascade MNv3-L->R101 | cascade (cascade escalate=0.05) | routed | -1.00 / +24.9% | -1.27 [-1.98, -0.59] | 94.9% | MNv3-L 95%, R101 5% | +27.9% | +1.65 [+1.39, +1.93] | +1.50 | - | - |
| 8 | energy | r8w2 A kmeans-acc20 | batch (delta=0.025) | routed | -0.97 / +7.3% | -0.87 [-1.39, -0.31] | 43.4% | R101 57%, MNv3-L 38%, R18 5% | +8.4% | +0.50 [+0.13, +0.90] | +0.49 | +0.88 / -52.9% | +0.00 / -96.2% |
| 8 | energy | r8w2 A kmeans-acc20 | sub (delta=0.0) | forced | -0.05 / -86.3% | +0.33 [-0.00, +0.70] | 20.3% | R101 80%, MNv3-L 10%, R18 9% | -86.7% | +1.13 [+0.82, +1.45] | +0.87 | +0.31 / -46.3% | +0.23 / -80.7% |
| 8 | energy | r8w2 A kmeans-acc20 | sub | fallback -> R101 | +0.00 / +0.0% | +0.00 [+0.00, +0.00] | 0.0% | R101 100% | -0.0% | - | - | - | - |
| 8 | energy | r8w2 A spectral-conf10 | batch (delta=0.025) | routed | -0.82 / +4.0% | -0.85 [-1.31, -0.39] | 37.4% | R101 63%, MNv3-L 37% | +3.3% | +0.29 [-0.09, +0.65] | +0.25 | +0.65 / -51.1% | +0.04 / -95.6% |
| 8 | energy | r8w2 A spectral-conf10 | sub (delta=0.015) | forced | -0.15 / -92.2% | +0.04 [-0.34, +0.37] | 24.6% | R101 75%, R18 14%, MNv3-L 10% | -88.6% | +1.06 [+0.75, +1.37] | +0.94 | +0.33 / -48.5% | +0.17 / -85.4% |
| 8 | energy | r8w2 A spectral-conf10 | sub | fallback -> R101 | +0.00 / +0.0% | +0.00 [+0.00, +0.00] | 0.0% | R101 100% | -0.0% | - | - | - | - |
| 8 | energy | r8w2 A superclass20 | batch (delta=0.025) | routed | -0.83 / +7.4% | -1.01 [-1.50, -0.52] | 40.9% | R101 59%, MNv3-L 40% | +5.8% | +0.21 [-0.16, +0.58] | +0.20 | +0.82 / -52.8% | +0.02 / -95.9% |
| 8 | energy | r8w2 A superclass20 | sub (delta=0.0) | forced | +0.10 / -77.8% | +0.22 [-0.05, +0.48] | 15.0% | R101 85%, R18 7%, MNv3-L 5%, EffB0 2% | -73.2% | +0.85 [+0.59, +1.13] | +0.77 | +0.21 / -45.3% | +0.32 / -72.4% |
| 8 | energy | r8w2 A superclass20 | sub | fallback -> R101 | +0.00 / +0.0% | +0.00 [+0.00, +0.00] | 0.0% | R101 100% | -0.0% | - | - | - | - |
| 8 | energy | r8w2 B good sets d=0 | batch (t=0.42) | forced | -0.79 / -1.2% | -0.94 [-1.38, -0.49] | 32.9% | R101 67%, MNv3-L 20%, EffB0 7%, R18 4%, R50 2% | -1.2% | +0.18 [-0.19, +0.57] | +0.13 | +0.54 / -50.3% | +0.13 / -93.4% |
| 8 | energy | r8w2 B good sets d=0 | batch | fallback -> R101 | +0.00 / +0.0% | +0.00 [+0.00, +0.00] | 0.0% | R101 100% | -0.0% | - | - | - | - |
| 8 | energy | r8w2 B good sets d=0 | sub (t=0.99) | forced | +0.15 / -33.2% | +0.01 [-0.04, +0.06] | 2.0% | R101 98% | -33.9% | +0.10 [+0.05, +0.16] | +0.08 | +0.03 / -44.6% | +0.15 / -33.8% |
| 8 | energy | r8w2 B good sets d=0 | sub | fallback -> R101 | +0.00 / +0.0% | +0.00 [+0.00, +0.00] | 0.0% | R101 100% | -0.0% | - | - | - | - |
| 8 | energy | r8w2 B good sets d=0.02 | batch (t=0.47) | routed | -0.93 / +2.4% | -0.69 [-1.15, -0.23] | 34.1% | R101 66%, MNv3-L 20%, R18 6%, EffB0 4%, R50 2%, R34 2% | +0.8% | +0.53 [+0.16, +0.89] | +0.47 | +0.59 / -50.6% | +0.10 / -93.6% |
| 8 | energy | r8w2 B good sets d=0.02 | sub (t=0.99) | forced | +0.00 / -41.4% | -0.02 [-0.10, +0.06] | 3.6% | R101 96%, EffB0 1%, MNv3-L 1% | -41.1% | +0.14 [+0.05, +0.22] | +0.12 | +0.06 / -44.7% | +0.16 / -41.5% |
| 8 | energy | r8w2 B good sets d=0.02 | sub | fallback -> R101 | +0.00 / +0.0% | +0.00 [+0.00, +0.00] | 0.0% | R101 100% | -0.0% | - | - | - | - |
| 8 | energy | r8w2 B good sets d=0.05 | batch (t=0.73) | forced | -0.97 / -0.5% | -0.93 [-1.38, -0.51] | 30.8% | R101 69%, MNv3-L 19%, R18 5%, R34 2%, EffB0 2%, R50 1% | -1.2% | +0.15 [-0.23, +0.49] | +0.11 | +0.47 / -49.9% | +0.11 / -91.0% |
| 8 | energy | r8w2 B good sets d=0.05 | batch | fallback -> R101 | +0.00 / +0.0% | +0.00 [+0.00, +0.00] | 0.0% | R101 100% | -0.0% | - | - | - | - |
| 8 | energy | r8w2 B good sets d=0.05 | sub (t=0.99) | forced | +0.00 / -60.4% | +0.11 [-0.11, +0.32] | 13.3% | R101 87%, R18 7%, MNv3-L 3%, EffB0 2%, R34 1% | -64.5% | +0.69 [+0.47, +0.90] | +0.64 | +0.20 / -45.0% | +0.29 / -69.6% |
| 8 | energy | r8w2 B good sets d=0.05 | sub | fallback -> R101 | +0.00 / +0.0% | +0.00 [+0.00, +0.00] | 0.0% | R101 100% | -0.0% | - | - | - | - |
| 8 | energy | tiny A kmeans-acc20 | batch (delta=0.025) | routed | -0.89 / +9.0% | -0.67 [-1.15, -0.19] | 37.6% | R101 62%, MNv3-L 35%, R18 2% | +9.9% | +0.46 [+0.07, +0.83] | +0.47 | +0.65 / -51.2% | +0.04 / -95.6% |
| 8 | energy | tiny A kmeans-acc20 | sub (delta=0.0) | forced | -0.15 / -70.3% | +0.07 [-0.21, +0.35] | 15.7% | R101 84%, MNv3-L 9%, R18 6% | -70.7% | +0.68 [+0.38, +0.95] | +0.57 | +0.23 / -45.4% | +0.34 / -74.8% |
| 8 | energy | tiny A kmeans-acc20 | sub | fallback -> R101 | +0.00 / +0.0% | +0.00 [+0.00, +0.00] | 0.0% | R101 100% | -0.0% | - | - | - | - |
| 8 | energy | tiny A spectral-conf10 | batch (delta=0.025) | routed | -0.76 / +7.4% | -0.66 [-1.13, -0.20] | 36.6% | R101 63%, MNv3-L 36% | +8.9% | +0.42 [+0.04, +0.80] | +0.42 | +0.62 / -50.6% | +0.01 / -95.4% |
| 8 | energy | tiny A spectral-conf10 | sub (delta=0.0) | forced | -0.05 / -76.2% | +0.24 [-0.03, +0.51] | 14.5% | R101 86%, MNv3-L 8%, R18 4%, R34 2% | -73.1% | +0.78 [+0.49, +1.06] | +0.70 | +0.21 / -45.3% | +0.31 / -71.4% |
| 8 | energy | tiny A spectral-conf10 | sub | fallback -> R101 | +0.00 / +0.0% | +0.00 [+0.00, +0.00] | 0.0% | R101 100% | -0.0% | - | - | - | - |
| 8 | energy | tiny A superclass20 | batch (delta=0.025) | routed | -0.70 / +9.2% | -1.11 [-1.56, -0.64] | 37.1% | R101 63%, MNv3-L 36% | +9.3% | -0.01 [-0.38, +0.36] | -0.01 | +0.65 / -51.1% | +0.03 / -95.6% |
| 8 | energy | tiny A superclass20 | sub (delta=0.0) | forced | +0.15 / -62.8% | +0.21 [-0.06, +0.47] | 12.4% | R101 88%, MNv3-L 6%, R18 5%, EffB0 1% | -62.6% | +0.68 [+0.45, +0.91] | +0.66 | +0.20 / -45.0% | +0.30 / -67.9% |
| 8 | energy | tiny A superclass20 | sub | fallback -> R101 | +0.00 / +0.0% | +0.00 [+0.00, +0.00] | 0.0% | R101 100% | -0.0% | - | - | - | - |
| 8 | energy | tiny B good sets d=0 | batch (t=0.37) | routed | -0.94 / +12.0% | -1.19 [-1.72, -0.69] | 45.7% | R101 54%, MNv3-L 30%, EffB0 10%, R18 4% | +13.6% | +0.28 [-0.15, +0.71] | +0.28 | +0.93 / -53.0% | -0.10 / -97.3% |
| 8 | energy | tiny B good sets d=0 | sub (t=0.99) | forced | +0.05 / -18.0% | +0.00 [+0.00, +0.00] | 0.1% | R101 100% | -17.5% | +0.00 [+0.00, +0.00] | +0.00 | +0.01 / -44.1% | -0.03 / -21.1% |
| 8 | energy | tiny B good sets d=0 | sub | fallback -> R101 | +0.00 / +0.0% | +0.00 [+0.00, +0.00] | 0.0% | R101 100% | -0.0% | - | - | - | - |
| 8 | energy | tiny B good sets d=0.02 | batch (t=0.45) | routed | -0.89 / +8.9% | -0.83 [-1.33, -0.34] | 38.5% | R101 62%, MNv3-L 25%, R18 7%, EffB0 5% | +10.2% | +0.47 [+0.07, +0.89] | +0.45 | +0.70 / -51.6% | +0.03 / -95.9% |
| 8 | energy | tiny B good sets d=0.02 | sub (t=0.99) | forced | +0.00 / -18.6% | +0.01 [-0.02, +0.04] | 0.4% | R101 100% | -19.4% | +0.03 [-0.00, +0.06] | +0.02 | +0.01 / -44.2% | -0.01 / -22.5% |
| 8 | energy | tiny B good sets d=0.02 | sub | fallback -> R101 | +0.00 / +0.0% | +0.00 [+0.00, +0.00] | 0.0% | R101 100% | -0.0% | - | - | - | - |
| 8 | energy | tiny B good sets d=0.05 | batch (t=0.67) | routed | -0.94 / +10.6% | -1.05 [-1.55, -0.56] | 39.4% | R101 61%, MNv3-L 32%, R18 5% | +11.4% | +0.22 [-0.20, +0.60] | +0.20 | +0.73 / -51.7% | -0.03 / -95.8% |
| 8 | energy | tiny B good sets d=0.05 | sub (t=0.99) | forced | +0.00 / -26.4% | +0.05 [-0.05, +0.14] | 2.7% | R101 97%, R18 2% | -25.7% | +0.17 [+0.09, +0.27] | +0.13 | +0.05 / -44.6% | +0.13 / -36.5% |
| 8 | energy | tiny B good sets d=0.05 | sub | fallback -> R101 | +0.00 / +0.0% | +0.00 [+0.00, +0.00] | 0.0% | R101 100% | -0.0% | - | - | - | - |
| 8 | latency | cascade MNv3-L->R101 | cascade (cascade escalate=0.05) | forced | -1.00 / -4.8% | -1.27 [-1.97, -0.58] | 94.9% | MNv3-L 95%, R101 5% | -0.9% | +1.65 [+1.38, +1.94] | +1.50 | - | - |
| 8 | latency | cascade MNv3-L->R101 | cascade | fallback -> R101 | +0.00 / +0.0% | +0.00 [+0.00, +0.00] | 0.0% | R101 100% | +0.0% | - | - | - | - |
| 8 | latency | r8w2 A kmeans-acc20 | batch (delta=0.02) | forced | -0.74 / -17.4% | -0.68 [-1.13, -0.25] | 31.0% | R101 69%, MNv3-L 15%, R50 10%, R18 3%, R34 3% | -16.5% | +0.32 [-0.02, +0.69] | +0.33 | +0.48 / -87.1% | +0.12 / -108.7% |
| 8 | latency | r8w2 A kmeans-acc20 | batch | fallback -> R101 | +0.00 / +0.0% | +0.00 [+0.00, +0.00] | 0.0% | R101 100% | +0.0% | - | - | - | - |
| 8 | latency | r8w2 A kmeans-acc20 | sub (delta=0.0) | forced | +0.10 / -110.2% | +0.22 [-0.10, +0.56] | 20.3% | R101 80%, R18 9%, R34 5%, R50 3%, MNv3-L 3% | -108.4% | +1.07 [+0.73, +1.37] | +0.82 | +0.31 / -91.1% | +0.23 / -104.3% |
| 8 | latency | r8w2 A kmeans-acc20 | sub | fallback -> R101 | +0.00 / +0.0% | +0.00 [+0.00, +0.00] | 0.0% | R101 100% | +0.0% | - | - | - | - |
| 8 | latency | r8w2 A spectral-conf10 | batch (delta=0.025) | forced | -0.92 / -12.0% | -1.18 [-1.64, -0.71] | 37.4% | R101 63%, MNv3-L 26%, R50 8%, R34 3% | -12.7% | +0.00 [-0.36, +0.40] | -0.03 | +0.65 / -85.0% | +0.04 / -110.3% |
| 8 | latency | r8w2 A spectral-conf10 | batch | fallback -> R101 | +0.00 / +0.0% | +0.00 [+0.00, +0.00] | 0.0% | R101 100% | +0.0% | - | - | - | - |
| 8 | latency | r8w2 A spectral-conf10 | sub (delta=0.0) | forced | +0.20 / -112.0% | +0.32 [+0.03, +0.62] | 18.5% | R101 82%, R34 8%, R18 5%, MNv3-L 4%, R50 1% | -108.2% | +1.10 [+0.83, +1.40] | +0.97 | +0.29 / -91.7% | +0.26 / -103.3% |
| 8 | latency | r8w2 A spectral-conf10 | sub | fallback -> R101 | +0.00 / +0.0% | +0.00 [+0.00, +0.00] | 0.0% | R101 100% | +0.0% | - | - | - | - |
| 8 | latency | r8w2 A superclass20 | batch (delta=0.02) | forced | -0.55 / -20.0% | -0.83 [-1.23, -0.45] | 26.6% | R101 73%, MNv3-L 20%, R50 5%, R34 1% | -20.3% | -0.01 [-0.33, +0.31] | -0.02 | +0.39 / -88.6% | +0.14 / -108.1% |
| 8 | latency | r8w2 A superclass20 | batch | fallback -> R101 | +0.00 / +0.0% | +0.00 [+0.00, +0.00] | 0.0% | R101 100% | +0.0% | - | - | - | - |
| 8 | latency | r8w2 A superclass20 | sub (delta=0.0) | forced | +0.20 / -103.2% | +0.18 [-0.10, +0.47] | 15.0% | R101 85%, R18 7%, MNv3-L 3%, EffB0 2%, R34 2%, R50 1% | -100.4% | +0.83 [+0.55, +1.12] | +0.74 | +0.21 / -93.0% | +0.32 / -97.6% |
| 8 | latency | r8w2 A superclass20 | sub | fallback -> R101 | +0.00 / +0.0% | +0.00 [+0.00, +0.00] | 0.0% | R101 100% | +0.0% | - | - | - | - |
| 8 | latency | r8w2 B good sets d=0 | batch (t=0.42) | forced | -0.80 / -16.9% | -1.10 [-1.57, -0.61] | 32.9% | R101 67%, MNv3-L 10%, R50 8%, EffB0 6%, R34 5%, R18 4% | -16.7% | +0.08 [-0.34, +0.50] | +0.04 | +0.54 / -86.5% | +0.13 / -109.7% |
| 8 | latency | r8w2 B good sets d=0 | batch | fallback -> R101 | +0.00 / +0.0% | +0.00 [+0.00, +0.00] | 0.0% | R101 100% | +0.0% | - | - | - | - |
| 8 | latency | r8w2 B good sets d=0 | sub (t=0.99) | forced | +0.10 / -51.3% | -0.01 [-0.07, +0.05] | 2.0% | R101 98% | -52.2% | +0.09 [+0.03, +0.15] | +0.06 | +0.03 / -84.2% | +0.15 / -55.9% |
| 8 | latency | r8w2 B good sets d=0 | sub | fallback -> R101 | +0.00 / +0.0% | +0.00 [+0.00, +0.00] | 0.0% | R101 100% | +0.0% | - | - | - | - |
| 8 | latency | r8w2 B good sets d=0.02 | batch (t=0.48) | forced | -0.88 / -15.1% | -0.84 [-1.29, -0.42] | 30.9% | R101 69%, MNv3-L 12%, R34 6%, R50 5%, R18 5%, EffB0 3% | -16.1% | +0.30 [-0.09, +0.68] | +0.25 | +0.47 / -87.2% | +0.12 / -108.7% |
| 8 | latency | r8w2 B good sets d=0.02 | batch | fallback -> R101 | +0.00 / +0.0% | +0.00 [+0.00, +0.00] | 0.0% | R101 100% | +0.0% | - | - | - | - |
| 8 | latency | r8w2 B good sets d=0.02 | sub (t=0.99) | forced | +0.00 / -61.8% | -0.01 [-0.10, +0.07] | 3.6% | R101 96%, EffB0 1% | -62.4% | +0.15 [+0.06, +0.23] | +0.14 | +0.06 / -86.9% | +0.16 / -64.3% |
| 8 | latency | r8w2 B good sets d=0.02 | sub | fallback -> R101 | +0.00 / +0.0% | +0.00 [+0.00, +0.00] | 0.0% | R101 100% | +0.0% | - | - | - | - |
| 8 | latency | r8w2 B good sets d=0.05 | batch (t=0.73) | forced | -0.98 / -14.6% | -1.24 [-1.64, -0.83] | 30.8% | R101 69%, MNv3-L 12%, R34 6%, R18 5%, R50 5%, EffB0 2% | -15.5% | -0.11 [-0.51, +0.26] | -0.15 | +0.47 / -87.2% | +0.11 / -108.8% |
| 8 | latency | r8w2 B good sets d=0.05 | batch | fallback -> R101 | +0.00 / +0.0% | +0.00 [+0.00, +0.00] | 0.0% | R101 100% | +0.0% | - | - | - | - |
| 8 | latency | r8w2 B good sets d=0.05 | sub (t=0.99) | forced | +0.00 / -87.2% | +0.12 [-0.09, +0.33] | 13.3% | R101 87%, R18 7%, MNv3-L 2%, R34 2%, EffB0 2%, R50 1% | -90.8% | +0.70 [+0.48, +0.91] | +0.64 | +0.20 / -93.6% | +0.29 / -95.0% |
| 8 | latency | r8w2 B good sets d=0.05 | sub | fallback -> R101 | +0.00 / +0.0% | +0.00 [+0.00, +0.00] | 0.0% | R101 100% | +0.0% | - | - | - | - |
| 8 | latency | tiny A kmeans-acc20 | batch (delta=0.02) | forced | -0.71 / -21.1% | -0.36 [-0.72, -0.01] | 25.0% | R101 75%, MNv3-L 15%, R50 6%, R34 2%, R18 2% | -19.0% | +0.44 [+0.08, +0.80] | +0.44 | +0.34 / -89.9% | +0.16 / -107.2% |
| 8 | latency | tiny A kmeans-acc20 | batch | fallback -> R101 | +0.00 / +0.0% | +0.00 [+0.00, +0.00] | 0.0% | R101 100% | +0.0% | - | - | - | - |
| 8 | latency | tiny A kmeans-acc20 | sub (delta=0.0) | forced | -0.25 / -98.9% | +0.01 [-0.29, +0.31] | 15.7% | R101 84%, R18 6%, R34 4%, MNv3-L 3%, R50 2% | -99.2% | +0.66 [+0.37, +0.92] | +0.53 | +0.23 / -92.8% | +0.34 / -99.8% |
| 8 | latency | tiny A kmeans-acc20 | sub | fallback -> R101 | +0.00 / +0.0% | +0.00 [+0.00, +0.00] | 0.0% | R101 100% | +0.0% | - | - | - | - |
| 8 | latency | tiny A spectral-conf10 | batch (delta=0.025) | forced | -0.85 / -13.0% | -0.72 [-1.17, -0.26] | 36.6% | R101 63%, MNv3-L 28%, R50 7%, R34 1% | -11.6% | +0.39 [+0.01, +0.78] | +0.39 | +0.62 / -85.4% | +0.01 / -110.3% |
| 8 | latency | tiny A spectral-conf10 | batch | fallback -> R101 | +0.00 / +0.0% | +0.00 [+0.00, +0.00] | 0.0% | R101 100% | +0.0% | - | - | - | - |
| 8 | latency | tiny A spectral-conf10 | sub (delta=0.0) | forced | -0.25 / -101.4% | +0.19 [-0.10, +0.47] | 14.5% | R101 86%, R34 5%, R18 4%, MNv3-L 3%, R50 2% | -98.5% | +0.77 [+0.53, +1.05] | +0.65 | +0.21 / -93.2% | +0.31 / -96.8% |
| 8 | latency | tiny A spectral-conf10 | sub | fallback -> R101 | +0.00 / +0.0% | +0.00 [+0.00, +0.00] | 0.0% | R101 100% | +0.0% | - | - | - | - |
| 8 | latency | tiny A superclass20 | batch (delta=0.025) | forced | -0.82 / -11.2% | -1.15 [-1.62, -0.69] | 37.1% | R101 63%, MNv3-L 26%, R50 8%, R34 2% | -11.1% | -0.01 [-0.41, +0.38] | -0.01 | +0.65 / -85.2% | +0.03 / -110.4% |
| 8 | latency | tiny A superclass20 | batch | fallback -> R101 | +0.00 / +0.0% | +0.00 [+0.00, +0.00] | 0.0% | R101 100% | +0.0% | - | - | - | - |
| 8 | latency | tiny A superclass20 | sub (delta=0.0) | forced | +0.20 / -92.4% | +0.08 [-0.18, +0.34] | 12.4% | R101 88%, R18 5%, MNv3-L 3%, R50 2%, R34 1%, EffB0 1% | -92.9% | +0.57 [+0.32, +0.81] | +0.56 | +0.20 / -93.8% | +0.30 / -93.1% |
| 8 | latency | tiny A superclass20 | sub | fallback -> R101 | +0.00 / +0.0% | +0.00 [+0.00, +0.00] | 0.0% | R101 100% | +0.0% | - | - | - | - |
| 8 | latency | tiny B good sets d=0 | batch (t=0.38) | forced | -0.92 / -12.3% | -1.23 [-1.78, -0.72] | 39.4% | R101 61%, MNv3-L 12%, R50 12%, EffB0 8%, R34 4%, R18 4% | -11.7% | +0.10 [-0.33, +0.54] | +0.10 | +0.73 / -84.6% | -0.03 / -110.2% |
| 8 | latency | tiny B good sets d=0 | batch | fallback -> R101 | +0.00 / +0.0% | +0.00 [+0.00, +0.00] | 0.0% | R101 100% | +0.0% | - | - | - | - |
| 8 | latency | tiny B good sets d=0 | sub (t=0.99) | forced | +0.05 / -37.6% | +0.00 [+0.00, +0.00] | 0.1% | R101 100% | -37.2% | +0.00 [+0.00, +0.00] | +0.00 | +0.01 / -78.9% | -0.03 / -41.8% |
| 8 | latency | tiny B good sets d=0 | sub | fallback -> R101 | +0.00 / +0.0% | +0.00 [+0.00, +0.00] | 0.0% | R101 100% | +0.0% | - | - | - | - |
| 8 | latency | tiny B good sets d=0.02 | batch (t=0.45) | forced | -0.98 / -10.5% | -1.06 [-1.58, -0.56] | 38.5% | R101 62%, MNv3-L 15%, R50 9%, R18 7%, R34 4%, EffB0 4% | -9.3% | +0.30 [-0.13, +0.71] | +0.27 | +0.70 / -84.8% | +0.03 / -110.3% |
| 8 | latency | tiny B good sets d=0.02 | batch | fallback -> R101 | +0.00 / +0.0% | +0.00 [+0.00, +0.00] | 0.0% | R101 100% | +0.0% | - | - | - | - |
| 8 | latency | tiny B good sets d=0.02 | sub (t=0.99) | forced | +0.00 / -38.9% | +0.01 [-0.02, +0.04] | 0.4% | R101 100% | -39.8% | +0.03 [-0.00, +0.06] | +0.01 | +0.01 / -79.2% | -0.01 / -43.4% |
| 8 | latency | tiny B good sets d=0.02 | sub | fallback -> R101 | +0.00 / +0.0% | +0.00 [+0.00, +0.00] | 0.0% | R101 100% | +0.0% | - | - | - | - |
| 8 | latency | tiny B good sets d=0.05 | batch (t=0.67) | forced | -0.96 / -8.4% | -1.34 [-1.77, -0.85] | 39.4% | R101 61%, MNv3-L 22%, R34 6%, R50 5%, R18 5% | -7.4% | +0.01 [-0.41, +0.42] | -0.01 | +0.73 / -84.6% | -0.03 / -110.2% |
| 8 | latency | tiny B good sets d=0.05 | batch | fallback -> R101 | +0.00 / +0.0% | +0.00 [+0.00, +0.00] | 0.0% | R101 100% | +0.0% | - | - | - | - |
| 8 | latency | tiny B good sets d=0.05 | sub (t=0.99) | forced | +0.00 / -50.1% | +0.05 [-0.04, +0.14] | 2.7% | R101 97%, R18 2% | -50.6% | +0.17 [+0.08, +0.27] | +0.13 | +0.05 / -85.7% | +0.13 / -58.9% |
| 8 | latency | tiny B good sets d=0.05 | sub | fallback -> R101 | +0.00 / +0.0% | +0.00 [+0.00, +0.00] | 0.0% | R101 100% | +0.0% | - | - | - | - |
| 16 | energy | cascade MNv3-L->R101 | cascade (cascade escalate=0.05) | routed | -1.00 / +14.5% | -1.27 [-1.98, -0.56] | 94.9% | MNv3-L 95%, R101 5% | +16.7% | +1.65 [+1.36, +1.93] | +1.50 | - | - |
| 16 | energy | r8w2 A kmeans-acc20 | batch (delta=0.02) | routed | -0.70 / +17.1% | -0.82 [-1.21, -0.42] | 26.1% | R101 74%, MNv3-L 14%, R50 8%, EffB0 3% | +17.4% | -0.05 [-0.43, +0.33] | -0.03 | +0.39 / -11.8% | +0.13 / -26.0% |
| 16 | energy | r8w2 A kmeans-acc20 | sub (delta=0.0) | forced | +0.05 / -49.7% | +0.23 [-0.10, +0.61] | 20.3% | R101 80%, R18 9%, R50 8%, EffB0 3% | -48.7% | +1.04 [+0.70, +1.37] | +1.00 | +0.31 / -14.6% | +0.23 / -30.7% |
| 16 | energy | r8w2 A kmeans-acc20 | sub | fallback -> R101 | +0.00 / +0.0% | +0.00 [+0.00, +0.00] | 0.0% | R101 100% | +0.0% | - | - | - | - |
| 16 | energy | r8w2 A spectral-conf10 | batch (delta=0.025) | routed | -0.84 / +22.6% | -1.01 [-1.46, -0.58] | 31.7% | R101 68%, MNv3-L 26%, R50 4%, EffB0 2% | +21.8% | -0.11 [-0.48, +0.25] | -0.07 | +0.50 / -10.1% | +0.11 / -19.7% |
| 16 | energy | r8w2 A spectral-conf10 | sub (delta=0.015) | forced | -0.20 / -54.7% | -0.05 [-0.41, +0.28] | 24.6% | R101 75%, R18 14%, MNv3-L 7%, R50 3% | -51.7% | +0.97 [+0.65, +1.29] | +0.93 | +0.33 / -12.6% | +0.17 / -27.3% |
| 16 | energy | r8w2 A spectral-conf10 | sub | fallback -> R101 | +0.00 / +0.0% | +0.00 [+0.00, +0.00] | 0.0% | R101 100% | +0.0% | - | - | - | - |
| 16 | energy | r8w2 A superclass20 | batch (delta=0.02) | routed | -0.52 / +16.1% | -0.55 [-0.87, -0.25] | 18.4% | R101 82%, MNv3-L 16%, EffB0 1% | +15.7% | -0.03 [-0.32, +0.27] | -0.01 | +0.28 / -15.7% | +0.25 / -32.6% |
| 16 | energy | r8w2 A superclass20 | sub (delta=0.0) | forced | +0.10 / -47.7% | +0.18 [-0.11, +0.44] | 15.0% | R101 85%, R18 7%, EffB0 4%, MNv3-L 2%, R50 2% | -46.5% | +0.81 [+0.54, +1.06] | +0.73 | +0.21 / -17.4% | +0.32 / -32.9% |
| 16 | energy | r8w2 A superclass20 | sub | fallback -> R101 | +0.00 / +0.0% | +0.00 [+0.00, +0.00] | 0.0% | R101 100% | +0.0% | - | - | - | - |
| 16 | energy | r8w2 B good sets d=0 | batch (t=0.39) | routed | -0.86 / +21.6% | -0.84 [-1.29, -0.40] | 35.8% | R101 64%, EffB0 19%, R50 12%, MNv3-L 3%, R18 2% | +21.2% | +0.35 [-0.03, +0.73] | +0.36 | +0.59 / -9.9% | +0.02 / -15.8% |
| 16 | energy | r8w2 B good sets d=0 | sub (t=0.99) | forced | +0.05 / -4.4% | +0.00 [-0.06, +0.05] | 2.0% | R101 98% | -5.0% | +0.10 [+0.03, +0.15] | +0.07 | +0.03 / -26.0% | +0.15 / -11.4% |
| 16 | energy | r8w2 B good sets d=0 | sub | fallback -> R101 | +0.00 / +0.0% | +0.00 [+0.00, +0.00] | 0.0% | R101 100% | +0.0% | - | - | - | - |
| 16 | energy | r8w2 B good sets d=0.02 | batch (t=0.45) | routed | -0.81 / +22.0% | -0.83 [-1.29, -0.39] | 32.5% | R101 68%, EffB0 10%, MNv3-L 10%, R50 9%, R18 3% | +20.5% | +0.25 [-0.17, +0.65] | +0.24 | +0.54 / -10.0% | +0.12 / -18.5% |
| 16 | energy | r8w2 B good sets d=0.02 | sub (t=0.99) | forced | -0.05 / -12.8% | -0.02 [-0.11, +0.07] | 3.6% | R101 96%, EffB0 2% | -12.5% | +0.14 [+0.05, +0.23] | +0.13 | +0.06 / -25.3% | +0.16 / -18.5% |
| 16 | energy | r8w2 B good sets d=0.02 | sub | fallback -> R101 | +0.00 / +0.0% | +0.00 [+0.00, +0.00] | 0.0% | R101 100% | +0.0% | - | - | - | - |
| 16 | energy | r8w2 B good sets d=0.05 | batch (t=0.71) | routed | -0.86 / +19.8% | -0.73 [-1.09, -0.39] | 26.4% | R101 74%, MNv3-L 15%, EffB0 5%, R50 3%, R34 2%, R18 1% | +19.0% | +0.12 [-0.25, +0.45] | +0.12 | +0.39 / -11.6% | +0.13 / -25.8% |
| 16 | energy | r8w2 B good sets d=0.05 | sub (t=0.99) | forced | +0.00 / -30.5% | +0.10 [-0.13, +0.35] | 13.3% | R101 87%, R18 7%, EffB0 2%, R50 1%, MNv3-L 1% | -34.2% | +0.69 [+0.45, +0.90] | +0.61 | +0.20 / -18.6% | +0.29 / -33.0% |
| 16 | energy | r8w2 B good sets d=0.05 | sub | fallback -> R101 | +0.00 / +0.0% | +0.00 [+0.00, +0.00] | 0.0% | R101 100% | +0.0% | - | - | - | - |
| 16 | energy | tiny A kmeans-acc20 | batch (delta=0.025) | routed | -0.98 / +25.2% | -1.05 [-1.54, -0.55] | 37.0% | R101 63%, MNv3-L 21%, R50 11%, EffB0 5% | +26.0% | +0.08 [-0.34, +0.46] | +0.07 | +0.64 / -9.8% | +0.02 / -14.8% |
| 16 | energy | tiny A kmeans-acc20 | sub (delta=0.0) | forced | -0.20 / -41.7% | +0.05 [-0.26, +0.36] | 15.7% | R101 84%, R18 6%, R50 6%, EffB0 3%, MNv3-L 1% | -44.1% | +0.67 [+0.39, +0.98] | +0.62 | +0.23 / -17.0% | +0.34 / -33.5% |
| 16 | energy | tiny A kmeans-acc20 | sub | fallback -> R101 | +0.00 / +0.0% | +0.00 [+0.00, +0.00] | 0.0% | R101 100% | +0.0% | - | - | - | - |
| 16 | energy | tiny A spectral-conf10 | batch (delta=0.025) | routed | -0.86 / +25.4% | -0.84 [-1.26, -0.42] | 31.7% | R101 68%, MNv3-L 27%, R50 3%, EffB0 2% | +25.8% | +0.07 [-0.31, +0.45] | +0.10 | +0.50 / -10.1% | +0.11 / -19.7% |
| 16 | energy | tiny A spectral-conf10 | sub (delta=0.0) | forced | -0.25 / -51.9% | +0.19 [-0.10, +0.50] | 14.5% | R101 86%, R50 5%, R18 4%, MNv3-L 2%, R34 2% | -49.5% | +0.74 [+0.47, +1.00] | +0.71 | +0.21 / -17.9% | +0.31 / -32.6% |
| 16 | energy | tiny A spectral-conf10 | sub | fallback -> R101 | +0.00 / +0.0% | +0.00 [+0.00, +0.00] | 0.0% | R101 100% | +0.0% | - | - | - | - |
| 16 | energy | tiny A superclass20 | batch (delta=0.025) | routed | -0.84 / +26.3% | -1.17 [-1.66, -0.73] | 36.3% | R101 64%, MNv3-L 30%, R50 4%, EffB0 2% | +28.0% | -0.11 [-0.49, +0.27] | -0.09 | +0.61 / -9.9% | -0.01 / -15.4% |
| 16 | energy | tiny A superclass20 | sub (delta=0.0) | forced | +0.10 / -37.0% | +0.12 [-0.14, +0.38] | 12.4% | R101 88%, R18 5%, R50 3%, EffB0 2%, MNv3-L 2% | -39.5% | +0.60 [+0.35, +0.83] | +0.59 | +0.20 / -19.0% | +0.30 / -32.9% |
| 16 | energy | tiny A superclass20 | sub | fallback -> R101 | +0.00 / +0.0% | +0.00 [+0.00, +0.00] | 0.0% | R101 100% | +0.0% | - | - | - | - |
| 16 | energy | tiny B good sets d=0 | batch (t=0.38) | routed | -0.89 / +23.2% | -0.73 [-1.19, -0.24] | 31.2% | R101 69%, EffB0 18%, R50 10%, MNv3-L 3% | +22.9% | +0.27 [-0.14, +0.67] | +0.29 | +0.48 / -10.2% | +0.12 / -20.4% |
| 16 | energy | tiny B good sets d=0 | sub (t=0.99) | routed | +0.05 / +9.1% | +0.00 [+0.00, +0.00] | 0.1% | R101 100% | +9.5% | +0.00 [+0.00, +0.00] | +0.00 | +0.01 / -27.0% | -0.03 / +3.4% |
| 16 | energy | tiny B good sets d=0.02 | batch (t=0.44) | routed | -0.98 / +25.5% | -0.75 [-1.23, -0.33] | 34.9% | R101 65%, EffB0 14%, R50 9%, MNv3-L 8%, R18 3% | +25.3% | +0.41 [-0.01, +0.80] | +0.41 | +0.59 / -9.9% | +0.04 / -16.6% |
| 16 | energy | tiny B good sets d=0.02 | sub (t=0.99) | routed | +0.00 / +8.3% | +0.01 [-0.02, +0.04] | 0.4% | R101 100% | +7.5% | +0.03 [-0.00, +0.06] | +0.02 | +0.01 / -27.0% | -0.01 / +1.7% |
| 16 | energy | tiny B good sets d=0.05 | batch (t=0.67) | routed | -0.87 / +25.7% | -0.73 [-1.19, -0.27] | 32.3% | R101 68%, MNv3-L 23%, EffB0 5%, R50 3%, R34 2% | +25.9% | +0.27 [-0.14, +0.66] | +0.27 | +0.54 / -10.0% | +0.12 / -18.5% |
| 16 | energy | tiny B good sets d=0.05 | sub (t=0.99) | routed | +0.00 / +0.3% | +0.05 [-0.03, +0.15] | 2.7% | R101 97%, R18 2% | +0.8% | +0.17 [+0.07, +0.27] | +0.16 | +0.05 / -25.7% | +0.13 / -13.8% |
| 16 | latency | cascade MNv3-L->R101 | cascade (cascade escalate=0.05) | forced | -1.00 / -43.7% | -1.27 [-1.93, -0.58] | 94.9% | MNv3-L 95%, R101 5% | -39.9% | +1.65 [+1.38, +1.93] | +1.50 | - | - |
| 16 | latency | cascade MNv3-L->R101 | cascade | fallback -> R101 | +0.00 / +0.0% | +0.00 [+0.00, +0.00] | 0.0% | R101 100% | +0.0% | - | - | - | - |
| 16 | latency | r8w2 A kmeans-acc20 | batch (delta=0.02) | forced | -0.69 / -25.9% | -0.80 [-1.25, -0.42] | 26.1% | R101 74%, MNv3-L 14%, R50 7%, EffB0 3% | -26.1% | -0.02 [-0.38, +0.37] | +0.00 | +0.39 / -78.3% | +0.13 / -102.1% |
| 16 | latency | r8w2 A kmeans-acc20 | batch | fallback -> R101 | +0.00 / +0.0% | +0.00 [+0.00, +0.00] | 0.0% | R101 100% | +0.0% | - | - | - | - |
| 16 | latency | r8w2 A kmeans-acc20 | sub (delta=0.0) | forced | +0.20 / -138.2% | +0.21 [-0.14, +0.58] | 20.3% | R101 80%, R18 9%, R34 5%, R50 3%, EffB0 2% | -136.0% | +1.07 [+0.77, +1.40] | +1.02 | +0.31 / -79.9% | +0.23 / -101.2% |
| 16 | latency | r8w2 A kmeans-acc20 | sub | fallback -> R101 | +0.00 / +0.0% | +0.00 [+0.00, +0.00] | 0.0% | R101 100% | +0.0% | - | - | - | - |
| 16 | latency | r8w2 A spectral-conf10 | batch (delta=0.025) | forced | -0.83 / -21.5% | -1.04 [-1.50, -0.59] | 31.7% | R101 68%, MNv3-L 26%, R50 4%, EffB0 2% | -22.7% | -0.14 [-0.51, +0.24] | -0.10 | +0.50 / -78.4% | +0.11 / -101.4% |
| 16 | latency | r8w2 A spectral-conf10 | batch | fallback -> R101 | +0.00 / +0.0% | +0.00 [+0.00, +0.00] | 0.0% | R101 100% | +0.0% | - | - | - | - |
| 16 | latency | r8w2 A spectral-conf10 | sub (delta=0.0) | forced | +0.25 / -134.1% | +0.26 [-0.03, +0.56] | 18.5% | R101 82%, R34 8%, R18 5%, MNv3-L 3%, R50 1% | -130.6% | +1.05 [+0.75, +1.32] | +0.98 | +0.29 / -80.8% | +0.26 / -101.1% |
| 16 | latency | r8w2 A spectral-conf10 | sub | fallback -> R101 | +0.00 / +0.0% | +0.00 [+0.00, +0.00] | 0.0% | R101 100% | +0.0% | - | - | - | - |
| 16 | latency | r8w2 A superclass20 | batch (delta=0.025) | forced | -1.00 / -17.5% | -1.13 [-1.62, -0.68] | 37.3% | R101 63%, MNv3-L 26%, R50 6%, EffB0 5% | -19.5% | +0.01 [-0.38, +0.42] | -0.00 | +0.65 / -80.9% | +0.04 / -104.0% |
| 16 | latency | r8w2 A superclass20 | batch | fallback -> R101 | +0.00 / +0.0% | +0.00 [+0.00, +0.00] | 0.0% | R101 100% | +0.0% | - | - | - | - |
| 16 | latency | r8w2 A superclass20 | sub (delta=0.005) | forced | +0.15 / -123.1% | +0.03 [-0.28, +0.32] | 19.0% | R101 81%, R18 8%, R34 6%, MNv3-L 3% | -127.4% | +0.86 [+0.58, +1.14] | +0.80 | +0.30 / -80.1% | +0.27 / -101.6% |
| 16 | latency | r8w2 A superclass20 | sub | fallback -> R101 | +0.00 / +0.0% | +0.00 [+0.00, +0.00] | 0.0% | R101 100% | +0.0% | - | - | - | - |
| 16 | latency | r8w2 B good sets d=0 | batch (t=0.38) | forced | -0.98 / -16.2% | -1.30 [-1.80, -0.82] | 40.6% | R101 59%, EffB0 21%, R50 11%, R34 3%, R18 3%, MNv3-L 3% | -16.5% | +0.10 [-0.33, +0.54] | +0.10 | +0.78 / -83.4% | +0.01 / -104.2% |
| 16 | latency | r8w2 B good sets d=0 | batch | fallback -> R101 | +0.00 / +0.0% | +0.00 [+0.00, +0.00] | 0.0% | R101 100% | +0.0% | - | - | - | - |
| 16 | latency | r8w2 B good sets d=0 | sub (t=0.99) | forced | +0.05 / -56.0% | -0.01 [-0.07, +0.05] | 2.0% | R101 98% | -57.4% | +0.09 [+0.03, +0.14] | +0.06 | +0.03 / -83.4% | +0.15 / -60.8% |
| 16 | latency | r8w2 B good sets d=0 | sub | fallback -> R101 | +0.00 / +0.0% | +0.00 [+0.00, +0.00] | 0.0% | R101 100% | +0.0% | - | - | - | - |
| 16 | latency | r8w2 B good sets d=0.02 | batch (t=0.44) | forced | -1.00 / -15.9% | -1.16 [-1.67, -0.65] | 36.8% | R101 63%, MNv3-L 11%, EffB0 11%, R50 8%, R34 5%, R18 3% | -17.4% | +0.11 [-0.35, +0.52] | +0.10 | +0.62 / -80.7% | +0.03 / -103.5% |
| 16 | latency | r8w2 B good sets d=0.02 | batch | fallback -> R101 | +0.00 / +0.0% | +0.00 [+0.00, +0.00] | 0.0% | R101 100% | +0.0% | - | - | - | - |
| 16 | latency | r8w2 B good sets d=0.02 | sub (t=0.99) | forced | -0.05 / -69.7% | -0.01 [-0.10, +0.08] | 3.6% | R101 96%, EffB0 2% | -70.5% | +0.15 [+0.06, +0.24] | +0.13 | +0.06 / -83.0% | +0.16 / -69.8% |
| 16 | latency | r8w2 B good sets d=0.02 | sub | fallback -> R101 | +0.00 / +0.0% | +0.00 [+0.00, +0.00] | 0.0% | R101 100% | +0.0% | - | - | - | - |
| 16 | latency | r8w2 B good sets d=0.05 | batch (t=0.71) | forced | -0.87 / -22.3% | -0.69 [-1.04, -0.37] | 26.4% | R101 74%, MNv3-L 15%, R34 5%, EffB0 3%, R50 3%, R18 1% | -24.1% | +0.18 [-0.16, +0.49] | +0.18 | +0.39 / -78.2% | +0.13 / -102.2% |
| 16 | latency | r8w2 B good sets d=0.05 | batch | fallback -> R101 | +0.00 / +0.0% | +0.00 [+0.00, +0.00] | 0.0% | R101 100% | +0.0% | - | - | - | - |
| 16 | latency | r8w2 B good sets d=0.05 | sub (t=0.99) | forced | +0.05 / -102.0% | +0.12 [-0.10, +0.33] | 13.3% | R101 87%, R18 7%, EffB0 2%, R34 2%, MNv3-L 1%, R50 1% | -107.8% | +0.71 [+0.49, +0.94] | +0.64 | +0.20 / -81.4% | +0.29 / -96.7% |
| 16 | latency | r8w2 B good sets d=0.05 | sub | fallback -> R101 | +0.00 / +0.0% | +0.00 [+0.00, +0.00] | 0.0% | R101 100% | +0.0% | - | - | - | - |
| 16 | latency | tiny A kmeans-acc20 | batch (delta=0.025) | forced | -0.95 / -16.1% | -1.12 [-1.65, -0.60] | 37.0% | R101 63%, MNv3-L 21%, R50 10%, EffB0 5%, R34 1% | -14.9% | +0.02 [-0.39, +0.42] | +0.01 | +0.64 / -80.7% | +0.02 / -103.6% |
| 16 | latency | tiny A kmeans-acc20 | batch | fallback -> R101 | +0.00 / +0.0% | +0.00 [+0.00, +0.00] | 0.0% | R101 100% | +0.0% | - | - | - | - |
| 16 | latency | tiny A kmeans-acc20 | sub (delta=0.0) | forced | -0.30 / -121.0% | +0.00 [-0.32, +0.31] | 15.7% | R101 84%, R18 6%, R34 4%, EffB0 2%, R50 2%, MNv3-L 1% | -126.3% | +0.66 [+0.36, +0.93] | +0.63 | +0.23 / -81.0% | +0.34 / -99.7% |
| 16 | latency | tiny A kmeans-acc20 | sub | fallback -> R101 | +0.00 / +0.0% | +0.00 [+0.00, +0.00] | 0.0% | R101 100% | +0.0% | - | - | - | - |
| 16 | latency | tiny A spectral-conf10 | batch (delta=0.025) | forced | -0.87 / -18.4% | -0.84 [-1.30, -0.42] | 31.7% | R101 68%, MNv3-L 27%, R50 3%, EffB0 2% | -18.0% | +0.07 [-0.32, +0.46] | +0.10 | +0.50 / -78.4% | +0.11 / -101.4% |
| 16 | latency | tiny A spectral-conf10 | batch | fallback -> R101 | +0.00 / +0.0% | +0.00 [+0.00, +0.00] | 0.0% | R101 100% | +0.0% | - | - | - | - |
| 16 | latency | tiny A spectral-conf10 | sub (delta=0.0) | forced | -0.15 / -121.7% | +0.18 [-0.10, +0.46] | 14.5% | R101 86%, R34 5%, R18 4%, MNv3-L 2%, R50 2% | -119.7% | +0.77 [+0.50, +1.03] | +0.73 | +0.21 / -81.7% | +0.31 / -97.5% |
| 16 | latency | tiny A spectral-conf10 | sub | fallback -> R101 | +0.00 / +0.0% | +0.00 [+0.00, +0.00] | 0.0% | R101 100% | +0.0% | - | - | - | - |
| 16 | latency | tiny A superclass20 | batch (delta=0.025) | forced | -0.82 / -17.0% | -1.17 [-1.65, -0.73] | 36.3% | R101 64%, MNv3-L 30%, R50 4%, EffB0 2% | -15.1% | -0.11 [-0.51, +0.32] | -0.09 | +0.61 / -80.4% | -0.01 / -103.3% |
| 16 | latency | tiny A superclass20 | batch | fallback -> R101 | +0.00 / +0.0% | +0.00 [+0.00, +0.00] | 0.0% | R101 100% | +0.0% | - | - | - | - |
| 16 | latency | tiny A superclass20 | sub (delta=0.0) | forced | +0.15 / -109.9% | +0.13 [-0.14, +0.38] | 12.4% | R101 88%, R18 5%, MNv3-L 2%, EffB0 2%, R50 2%, R34 1% | -114.6% | +0.62 [+0.36, +0.88] | +0.61 | +0.20 / -81.2% | +0.30 / -95.6% |
| 16 | latency | tiny A superclass20 | sub | fallback -> R101 | +0.00 / +0.0% | +0.00 [+0.00, +0.00] | 0.0% | R101 100% | +0.0% | - | - | - | - |
| 16 | latency | tiny B good sets d=0 | batch (t=0.38) | forced | -0.87 / -18.5% | -0.78 [-1.25, -0.31] | 31.2% | R101 69%, EffB0 18%, R50 8%, MNv3-L 3%, R34 1% | -18.9% | +0.24 [-0.17, +0.66] | +0.26 | +0.48 / -78.2% | +0.12 / -101.4% |
| 16 | latency | tiny B good sets d=0 | batch | fallback -> R101 | +0.00 / +0.0% | +0.00 [+0.00, +0.00] | 0.0% | R101 100% | +0.0% | - | - | - | - |
| 16 | latency | tiny B good sets d=0 | sub (t=0.99) | forced | +0.05 / -38.0% | +0.00 [+0.00, +0.00] | 0.1% | R101 100% | -37.5% | +0.00 [+0.00, +0.00] | +0.00 | +0.01 / -86.2% | -0.03 / -44.8% |
| 16 | latency | tiny B good sets d=0 | sub | fallback -> R101 | +0.00 / +0.0% | +0.00 [+0.00, +0.00] | 0.0% | R101 100% | +0.0% | - | - | - | - |
| 16 | latency | tiny B good sets d=0.02 | batch (t=0.44) | forced | -0.97 / -15.8% | -0.82 [-1.29, -0.34] | 34.9% | R101 65%, EffB0 13%, MNv3-L 8%, R50 8%, R18 3%, R34 2% | -15.0% | +0.36 [-0.07, +0.76] | +0.36 | +0.59 / -79.9% | +0.04 / -102.4% |
| 16 | latency | tiny B good sets d=0.02 | batch | fallback -> R101 | +0.00 / +0.0% | +0.00 [+0.00, +0.00] | 0.0% | R101 100% | +0.0% | - | - | - | - |
| 16 | latency | tiny B good sets d=0.02 | sub (t=0.99) | forced | +0.00 / -39.6% | +0.01 [-0.02, +0.05] | 0.4% | R101 100% | -40.6% | +0.03 [-0.00, +0.07] | +0.02 | +0.01 / -86.1% | -0.01 / -46.6% |
| 16 | latency | tiny B good sets d=0.02 | sub | fallback -> R101 | +0.00 / +0.0% | +0.00 [+0.00, +0.00] | 0.0% | R101 100% | +0.0% | - | - | - | - |
| 16 | latency | tiny B good sets d=0.05 | batch (t=0.67) | forced | -0.86 / -17.1% | -0.78 [-1.28, -0.32] | 32.3% | R101 68%, MNv3-L 23%, EffB0 4%, R34 4%, R50 2% | -16.6% | +0.24 [-0.16, +0.63] | +0.23 | +0.54 / -78.4% | +0.12 / -101.9% |
| 16 | latency | tiny B good sets d=0.05 | batch | fallback -> R101 | +0.00 / +0.0% | +0.00 [+0.00, +0.00] | 0.0% | R101 100% | +0.0% | - | - | - | - |
| 16 | latency | tiny B good sets d=0.05 | sub (t=0.99) | forced | +0.00 / -49.7% | +0.05 [-0.04, +0.14] | 2.7% | R101 97%, R18 2% | -49.8% | +0.17 [+0.07, +0.27] | +0.16 | +0.05 / -83.1% | +0.13 / -63.9% |
| 16 | latency | tiny B good sets d=0.05 | sub | fallback -> R101 | +0.00 / +0.0% | +0.00 [+0.00, +0.00] | 0.0% | R101 100% | +0.0% | - | - | - | - |
| 32 | energy | cascade MNv3-L->R101 | cascade (cascade escalate=0.05) | forced | -0.97 / -7.3% | -1.27 [-1.95, -0.57] | 94.9% | MNv3-L 95%, R101 5% | -7.0% | +1.66 [+1.37, +1.96] | +1.51 | - | - |
| 32 | energy | cascade MNv3-L->R101 | cascade | fallback -> R101 | +0.00 / +0.0% | +0.00 [+0.00, +0.00] | 0.0% | R101 100% | -0.0% | - | - | - | - |
| 32 | energy | r8w2 A kmeans-acc20 | batch (delta=0.02) | routed | -0.55 / +7.7% | -0.56 [-0.90, -0.22] | 18.9% | R101 81%, MNv3-L 19% | +7.5% | -0.01 [-0.31, +0.29] | -0.01 | +0.30 / -24.7% | +0.26 / -29.8% |
| 32 | energy | r8w2 A kmeans-acc20 | sub (delta=0.02) | forced | -0.34 / -76.6% | -0.19 [-0.63, +0.27] | 38.0% | R101 62%, R18 18%, MNv3-L 16%, R34 3% | -78.7% | +1.36 [+0.98, +1.74] | +1.28 | +0.67 / -21.9% | +0.01 / -15.9% |
| 32 | energy | r8w2 A kmeans-acc20 | sub | fallback -> R101 | +0.00 / +0.0% | +0.00 [+0.00, +0.00] | 0.0% | R101 100% | -0.0% | - | - | - | - |
| 32 | energy | r8w2 A spectral-conf10 | batch (delta=0.025) | routed | -0.90 / +15.1% | -1.02 [-1.49, -0.59] | 25.6% | R101 74%, MNv3-L 26% | +11.9% | -0.26 [-0.64, +0.14] | -0.27 | +0.38 / -21.8% | +0.12 / -20.1% |
| 32 | energy | r8w2 A spectral-conf10 | sub (delta=0.02) | forced | -0.05 / -58.0% | -0.36 [-0.70, +0.01] | 28.5% | R101 72%, R18 15%, MNv3-L 11%, R34 2% | -61.4% | +0.82 [+0.46, +1.17] | +0.80 | +0.43 / -20.3% | +0.07 / -18.1% |
| 32 | energy | r8w2 A spectral-conf10 | sub | fallback -> R101 | +0.00 / +0.0% | +0.00 [+0.00, +0.00] | 0.0% | R101 100% | -0.0% | - | - | - | - |
| 32 | energy | r8w2 A superclass20 | batch (delta=0.025) | routed | -0.89 / +19.1% | -0.87 [-1.35, -0.44] | 33.0% | R101 67%, MNv3-L 33% | +16.8% | +0.12 [-0.26, +0.49] | +0.10 | +0.54 / -20.2% | +0.11 / -15.7% |
| 32 | energy | r8w2 A superclass20 | sub (delta=0.005) | forced | +0.15 / -78.3% | +0.02 [-0.27, +0.33] | 19.0% | R101 81%, R18 8%, R34 6%, MNv3-L 4% | -79.2% | +0.85 [+0.56, +1.16] | +0.77 | +0.30 / -24.6% | +0.26 / -29.5% |
| 32 | energy | r8w2 A superclass20 | sub | fallback -> R101 | +0.00 / +0.0% | +0.00 [+0.00, +0.00] | 0.0% | R101 100% | -0.0% | - | - | - | - |
| 32 | energy | r8w2 B good sets d=0 | batch (t=0.37) | routed | -0.97 / +17.6% | -1.23 [-1.77, -0.76] | 41.3% | R101 59%, MNv3-L 24%, EffB0 15%, R34 1% | +18.0% | +0.07 [-0.33, +0.48] | +0.08 | +0.83 / -25.0% | +0.00 / -17.3% |
| 32 | energy | r8w2 B good sets d=0 | sub (t=0.99) | forced | +0.15 / -23.9% | -0.01 [-0.07, +0.05] | 2.0% | R101 98% | -24.4% | +0.09 [+0.04, +0.15] | +0.10 | +0.03 / -35.3% | +0.15 / -29.2% |
| 32 | energy | r8w2 B good sets d=0 | sub | fallback -> R101 | +0.00 / +0.0% | +0.00 [+0.00, +0.00] | 0.0% | R101 100% | -0.0% | - | - | - | - |
| 32 | energy | r8w2 B good sets d=0.02 | batch (t=0.43) | routed | -0.86 / +17.9% | -1.09 [-1.56, -0.65] | 30.8% | R101 69%, MNv3-L 22%, EffB0 5%, R34 2%, R50 1% | +13.4% | -0.13 [-0.52, +0.27] | -0.13 | +0.47 / -20.7% | +0.08 / -16.5% |
| 32 | energy | r8w2 B good sets d=0.02 | sub (t=0.99) | forced | +0.00 / -37.7% | -0.03 [-0.11, +0.06] | 3.6% | R101 96%, EffB0 1% | -38.5% | +0.14 [+0.05, +0.22] | +0.13 | +0.06 / -32.0% | +0.16 / -35.4% |
| 32 | energy | r8w2 B good sets d=0.02 | sub | fallback -> R101 | +0.00 / +0.0% | +0.00 [+0.00, +0.00] | 0.0% | R101 100% | -0.0% | - | - | - | - |
| 32 | energy | r8w2 B good sets d=0.05 | batch (t=0.68) | routed | -0.91 / +18.0% | -0.96 [-1.41, -0.55] | 32.4% | R101 68%, MNv3-L 28%, R34 3% | +15.9% | +0.02 [-0.38, +0.37] | +0.03 | +0.54 / -20.7% | +0.10 / -15.6% |
| 32 | energy | r8w2 B good sets d=0.05 | sub (t=0.99) | forced | +0.01 / -65.5% | +0.12 [-0.11, +0.32] | 13.3% | R101 87%, R18 7%, MNv3-L 2%, EffB0 2%, R34 2% | -74.9% | +0.71 [+0.49, +0.94] | +0.66 | +0.20 / -26.1% | +0.28 / -37.2% |
| 32 | energy | r8w2 B good sets d=0.05 | sub | fallback -> R101 | +0.00 / +0.0% | +0.00 [+0.00, +0.00] | 0.0% | R101 100% | -0.0% | - | - | - | - |
| 32 | energy | tiny A kmeans-acc20 | batch (delta=0.025) | routed | -0.86 / +19.1% | -1.24 [-1.73, -0.81] | 34.3% | R101 66%, MNv3-L 34% | +21.7% | -0.22 [-0.60, +0.13] | -0.24 | +0.59 / -20.3% | +0.07 / -16.0% |
| 32 | energy | tiny A kmeans-acc20 | sub (delta=0.02) | forced | -0.64 / -67.3% | -0.42 [-0.85, -0.03] | 32.3% | R101 68%, MNv3-L 15%, R18 13%, R34 3% | -71.7% | +0.88 [+0.50, +1.25] | +0.82 | +0.54 / -20.8% | +0.10 / -15.4% |
| 32 | energy | tiny A kmeans-acc20 | sub | fallback -> R101 | +0.00 / +0.0% | +0.00 [+0.00, +0.00] | 0.0% | R101 100% | -0.0% | - | - | - | - |
| 32 | energy | tiny A spectral-conf10 | batch (delta=0.025) | routed | -0.73 / +15.0% | -0.92 [-1.35, -0.53] | 25.6% | R101 74%, MNv3-L 26% | +15.9% | -0.17 [-0.52, +0.19] | -0.17 | +0.38 / -21.8% | +0.12 / -20.1% |
| 32 | energy | tiny A spectral-conf10 | sub (delta=0.025) | forced | -0.89 / -60.1% | -0.34 [-0.71, +0.05] | 33.3% | R101 67%, MNv3-L 16%, R18 14%, R34 3% | -62.9% | +0.99 [+0.63, +1.34] | +0.94 | +0.55 / -20.1% | +0.10 / -15.7% |
| 32 | energy | tiny A spectral-conf10 | sub | fallback -> R101 | +0.00 / +0.0% | +0.00 [+0.00, +0.00] | 0.0% | R101 100% | -0.0% | - | - | - | - |
| 32 | energy | tiny A superclass20 | batch (delta=0.025) | routed | -0.79 / +17.5% | -0.83 [-1.27, -0.43] | 28.8% | R101 71%, MNv3-L 29% | +18.0% | +0.02 [-0.36, +0.38] | +0.02 | +0.43 / -20.3% | +0.07 / -17.5% |
| 32 | energy | tiny A superclass20 | sub (delta=0.0) | forced | +0.10 / -69.5% | +0.18 [-0.10, +0.43] | 12.4% | R101 88%, MNv3-L 5%, R18 5%, R34 1%, EffB0 1% | -68.5% | +0.67 [+0.40, +0.92] | +0.64 | +0.20 / -26.2% | +0.29 / -37.6% |
| 32 | energy | tiny A superclass20 | sub | fallback -> R101 | +0.00 / +0.0% | +0.00 [+0.00, +0.00] | 0.0% | R101 100% | -0.0% | - | - | - | - |
| 32 | energy | tiny B good sets d=0 | batch (t=0.37) | routed | -0.79 / +17.2% | -1.20 [-1.66, -0.81] | 31.4% | R101 69%, MNv3-L 22%, EffB0 9% | +17.1% | -0.23 [-0.62, +0.18] | -0.23 | +0.49 / -21.0% | +0.10 / -16.1% |
| 32 | energy | tiny B good sets d=0 | sub (t=0.99) | forced | +0.05 / -2.9% | +0.00 [+0.00, +0.00] | 0.1% | R101 100% | -1.8% | +0.00 [+0.00, +0.00] | +0.00 | +0.01 / -40.0% | -0.03 / -9.8% |
| 32 | energy | tiny B good sets d=0 | sub | fallback -> R101 | +0.00 / +0.0% | +0.00 [+0.00, +0.00] | 0.0% | R101 100% | -0.0% | - | - | - | - |
| 32 | energy | tiny B good sets d=0.02 | batch (t=0.43) | routed | -0.86 / +20.6% | -1.14 [-1.64, -0.68] | 34.6% | R101 65%, MNv3-L 32%, EffB0 1% | +21.5% | -0.11 [-0.50, +0.28] | -0.10 | +0.59 / -20.3% | +0.04 / -15.6% |
| 32 | energy | tiny B good sets d=0.02 | sub (t=0.99) | forced | +0.00 / -4.0% | +0.01 [-0.02, +0.05] | 0.4% | R101 100% | -5.9% | +0.03 [-0.00, +0.06] | +0.03 | +0.01 / -39.9% | +0.00 / -13.1% |
| 32 | energy | tiny B good sets d=0.02 | sub | fallback -> R101 | +0.00 / +0.0% | +0.00 [+0.00, +0.00] | 0.0% | R101 100% | -0.0% | - | - | - | - |
| 32 | energy | tiny B good sets d=0.05 | batch (t=0.66) | routed | -0.99 / +21.7% | -1.10 [-1.60, -0.64] | 35.3% | R101 65%, MNv3-L 34%, R34 2% | +22.2% | -0.07 [-0.40, +0.31] | -0.05 | +0.59 / -20.5% | +0.01 / -15.7% |
| 32 | energy | tiny B good sets d=0.05 | sub (t=0.99) | forced | +0.00 / -16.4% | +0.05 [-0.06, +0.15] | 2.7% | R101 97%, R18 2% | -15.6% | +0.17 [+0.07, +0.27] | +0.15 | +0.05 / -33.6% | +0.12 / -32.3% |
| 32 | energy | tiny B good sets d=0.05 | sub | fallback -> R101 | +0.00 / +0.0% | +0.00 [+0.00, +0.00] | 0.0% | R101 100% | -0.0% | - | - | - | - |
| 32 | latency | cascade MNv3-L->R101 | cascade (cascade escalate=0.8) | forced | +0.40 / -39.6% | +0.29 [+0.17, +0.42] | 20.3% | R101 80%, MNv3-L 20% | -39.8% | +1.07 [+0.91, +1.21] | +0.89 | - | - |
| 32 | latency | cascade MNv3-L->R101 | cascade | fallback -> R101 | +0.00 / +0.0% | +0.00 [+0.00, +0.00] | 0.0% | R101 100% | +0.0% | - | - | - | - |
| 32 | latency | r8w2 A kmeans-acc20 | batch (delta=0.02) | forced | -0.55 / -9.1% | -0.56 [-0.92, -0.21] | 18.9% | R101 81%, MNv3-L 19% | -9.3% | -0.01 [-0.32, +0.30] | -0.01 | +0.30 / -40.0% | +0.26 / -53.5% |
| 32 | latency | r8w2 A kmeans-acc20 | batch | fallback -> R101 | +0.00 / +0.0% | +0.00 [+0.00, +0.00] | 0.0% | R101 100% | +0.0% | - | - | - | - |
| 32 | latency | r8w2 A kmeans-acc20 | sub (delta=0.0) | forced | +0.10 / -110.7% | +0.30 [-0.02, +0.59] | 20.3% | R101 80%, R18 9%, MNv3-L 5%, R34 5% | -106.5% | +1.15 [+0.81, +1.46] | +1.11 | +0.31 / -40.4% | +0.22 / -53.3% |
| 32 | latency | r8w2 A kmeans-acc20 | sub | fallback -> R101 | +0.00 / +0.0% | +0.00 [+0.00, +0.00] | 0.0% | R101 100% | +0.0% | - | - | - | - |
| 32 | latency | r8w2 A spectral-conf10 | batch (delta=0.025) | forced | -0.90 / -1.9% | -1.02 [-1.47, -0.59] | 25.6% | R101 74%, MNv3-L 26% | -5.0% | -0.26 [-0.66, +0.11] | -0.27 | +0.38 / -41.0% | +0.12 / -54.1% |
| 32 | latency | r8w2 A spectral-conf10 | batch | fallback -> R101 | +0.00 / +0.0% | +0.00 [+0.00, +0.00] | 0.0% | R101 100% | +0.0% | - | - | - | - |
| 32 | latency | r8w2 A spectral-conf10 | sub (delta=0.02) | forced | -0.05 / -89.6% | -0.36 [-0.74, +0.01] | 28.5% | R101 72%, R18 15%, MNv3-L 11%, R34 2% | -91.3% | +0.82 [+0.49, +1.18] | +0.80 | +0.43 / -42.3% | +0.07 / -54.3% |
| 32 | latency | r8w2 A spectral-conf10 | sub | fallback -> R101 | +0.00 / +0.0% | +0.00 [+0.00, +0.00] | 0.0% | R101 100% | +0.0% | - | - | - | - |
| 32 | latency | r8w2 A superclass20 | batch (delta=0.025) | routed | -0.89 / +2.0% | -0.87 [-1.30, -0.43] | 33.0% | R101 67%, MNv3-L 33% | -0.2% | +0.12 [-0.27, +0.51] | +0.10 | +0.54 / -44.7% | +0.11 / -56.2% |
| 32 | latency | r8w2 A superclass20 | sub (delta=0.005) | forced | +0.15 / -96.4% | +0.02 [-0.28, +0.33] | 19.0% | R101 81%, R18 8%, R34 6%, MNv3-L 4% | -97.5% | +0.85 [+0.51, +1.15] | +0.77 | +0.30 / -40.0% | +0.26 / -53.5% |
| 32 | latency | r8w2 A superclass20 | sub | fallback -> R101 | +0.00 / +0.0% | +0.00 [+0.00, +0.00] | 0.0% | R101 100% | +0.0% | - | - | - | - |
| 32 | latency | r8w2 B good sets d=0 | batch (t=0.37) | routed | -0.96 / +3.3% | -1.23 [-1.79, -0.76] | 41.3% | R101 59%, MNv3-L 24%, EffB0 15%, R34 1% | +4.1% | +0.07 [-0.35, +0.50] | +0.08 | +0.83 / -48.5% | +0.00 / -58.9% |
| 32 | latency | r8w2 B good sets d=0 | sub (t=0.99) | forced | +0.15 / -41.4% | -0.01 [-0.07, +0.05] | 2.0% | R101 98% | -42.1% | +0.09 [+0.03, +0.15] | +0.10 | +0.03 / -54.1% | +0.15 / -43.0% |
| 32 | latency | r8w2 B good sets d=0 | sub | fallback -> R101 | +0.00 / +0.0% | +0.00 [+0.00, +0.00] | 0.0% | R101 100% | +0.0% | - | - | - | - |
| 32 | latency | r8w2 B good sets d=0.02 | batch (t=0.43) | routed | -0.88 / +1.9% | -1.07 [-1.52, -0.63] | 30.8% | R101 69%, MNv3-L 22%, EffB0 4%, R34 2%, R50 2% | -1.9% | -0.12 [-0.49, +0.25] | -0.11 | +0.47 / -43.4% | +0.08 / -54.8% |
| 32 | latency | r8w2 B good sets d=0.02 | sub (t=0.99) | forced | +0.00 / -57.4% | -0.02 [-0.10, +0.06] | 3.6% | R101 96%, EffB0 1% | -60.2% | +0.15 [+0.06, +0.24] | +0.14 | +0.06 / -49.7% | +0.16 / -48.7% |
| 32 | latency | r8w2 B good sets d=0.02 | sub | fallback -> R101 | +0.00 / +0.0% | +0.00 [+0.00, +0.00] | 0.0% | R101 100% | +0.0% | - | - | - | - |
| 32 | latency | r8w2 B good sets d=0.05 | batch (t=0.68) | routed | -0.91 / +2.6% | -0.96 [-1.44, -0.55] | 32.4% | R101 68%, MNv3-L 28%, R34 3% | -0.3% | +0.02 [-0.35, +0.39] | +0.03 | +0.54 / -44.8% | +0.10 / -55.9% |
| 32 | latency | r8w2 B good sets d=0.05 | sub (t=0.99) | forced | +0.01 / -87.8% | +0.13 [-0.08, +0.34] | 13.3% | R101 87%, R18 7%, MNv3-L 2%, R34 2%, EffB0 2% | -96.6% | +0.72 [+0.50, +0.94] | +0.68 | +0.20 / -39.4% | +0.28 / -54.5% |
| 32 | latency | r8w2 B good sets d=0.05 | sub | fallback -> R101 | +0.00 / +0.0% | +0.00 [+0.00, +0.00] | 0.0% | R101 100% | +0.0% | - | - | - | - |
| 32 | latency | tiny A kmeans-acc20 | batch (delta=0.025) | routed | -0.86 / +1.3% | -1.24 [-1.73, -0.76] | 34.3% | R101 66%, MNv3-L 34% | +3.8% | -0.22 [-0.60, +0.15] | -0.24 | +0.59 / -45.1% | +0.07 / -56.2% |
| 32 | latency | tiny A kmeans-acc20 | sub (delta=0.0) | forced | -0.35 / -93.3% | -0.02 [-0.29, +0.26] | 15.7% | R101 84%, R18 6%, MNv3-L 5%, R34 4% | -94.6% | +0.63 [+0.35, +0.90] | +0.60 | +0.23 / -39.3% | +0.33 / -53.8% |
| 32 | latency | tiny A kmeans-acc20 | sub | fallback -> R101 | +0.00 / +0.0% | +0.00 [+0.00, +0.00] | 0.0% | R101 100% | +0.0% | - | - | - | - |
| 32 | latency | tiny A spectral-conf10 | batch (delta=0.025) | forced | -0.73 / -2.7% | -0.92 [-1.35, -0.51] | 25.6% | R101 74%, MNv3-L 26% | -1.8% | -0.17 [-0.55, +0.18] | -0.17 | +0.38 / -41.0% | +0.12 / -54.1% |
| 32 | latency | tiny A spectral-conf10 | batch | fallback -> R101 | +0.00 / +0.0% | +0.00 [+0.00, +0.00] | 0.0% | R101 100% | +0.0% | - | - | - | - |
| 32 | latency | tiny A spectral-conf10 | sub (delta=0.0) | forced | -0.19 / -85.0% | +0.22 [-0.03, +0.50] | 14.5% | R101 86%, R34 5%, MNv3-L 5%, R18 4% | -85.3% | +0.80 [+0.53, +1.09] | +0.79 | +0.21 / -39.4% | +0.30 / -54.4% |
| 32 | latency | tiny A spectral-conf10 | sub | fallback -> R101 | +0.00 / +0.0% | +0.00 [+0.00, +0.00] | 0.0% | R101 100% | +0.0% | - | - | - | - |
| 32 | latency | tiny A superclass20 | batch (delta=0.025) | forced | -0.79 / -0.2% | -0.83 [-1.28, -0.41] | 28.8% | R101 71%, MNv3-L 29% | +0.3% | +0.02 [-0.39, +0.39] | +0.02 | +0.43 / -42.0% | +0.07 / -54.6% |
| 32 | latency | tiny A superclass20 | batch | fallback -> R101 | +0.00 / +0.0% | +0.00 [+0.00, +0.00] | 0.0% | R101 100% | +0.0% | - | - | - | - |
| 32 | latency | tiny A superclass20 | sub (delta=0.005) | forced | -0.15 / -91.3% | +0.10 [-0.16, +0.38] | 15.3% | R101 85%, R18 6%, R34 5%, MNv3-L 4% | -93.6% | +0.74 [+0.48, +1.03] | +0.71 | +0.21 / -39.3% | +0.30 / -53.3% |
| 32 | latency | tiny A superclass20 | sub | fallback -> R101 | +0.00 / +0.0% | +0.00 [+0.00, +0.00] | 0.0% | R101 100% | +0.0% | - | - | - | - |
| 32 | latency | tiny B good sets d=0 | batch (t=0.37) | routed | -0.80 / +1.6% | -1.21 [-1.69, -0.77] | 31.4% | R101 69%, MNv3-L 22%, EffB0 9% | +1.1% | -0.24 [-0.62, +0.14] | -0.24 | +0.49 / -44.1% | +0.10 / -54.9% |
| 32 | latency | tiny B good sets d=0 | sub (t=0.99) | forced | +0.05 / -19.9% | +0.00 [+0.00, +0.00] | 0.1% | R101 100% | -19.0% | +0.00 [+0.00, +0.00] | +0.00 | +0.01 / -61.4% | -0.03 / -25.7% |
| 32 | latency | tiny B good sets d=0 | sub | fallback -> R101 | +0.00 / +0.0% | +0.00 [+0.00, +0.00] | 0.0% | R101 100% | +0.0% | - | - | - | - |
| 32 | latency | tiny B good sets d=0.02 | batch (t=0.43) | routed | -0.87 / +3.3% | -1.14 [-1.55, -0.73] | 34.6% | R101 65%, MNv3-L 32% | +4.2% | -0.11 [-0.50, +0.26] | -0.10 | +0.59 / -45.3% | +0.04 / -56.0% |
| 32 | latency | tiny B good sets d=0.02 | sub (t=0.99) | forced | +0.00 / -22.3% | +0.01 [-0.02, +0.05] | 0.4% | R101 100% | -23.9% | +0.03 [-0.00, +0.07] | +0.03 | +0.01 / -61.1% | +0.00 / -28.6% |
| 32 | latency | tiny B good sets d=0.02 | sub | fallback -> R101 | +0.00 / +0.0% | +0.00 [+0.00, +0.00] | 0.0% | R101 100% | +0.0% | - | - | - | - |
| 32 | latency | tiny B good sets d=0.05 | batch (t=0.66) | routed | -0.99 / +4.0% | -1.10 [-1.56, -0.65] | 35.3% | R101 65%, MNv3-L 34%, R34 2% | +4.6% | -0.07 [-0.43, +0.32] | -0.05 | +0.59 / -45.7% | +0.01 / -56.1% |
| 32 | latency | tiny B good sets d=0.05 | sub (t=0.99) | forced | +0.00 / -32.6% | +0.05 [-0.05, +0.15] | 2.7% | R101 97%, R18 2% | -33.6% | +0.17 [+0.07, +0.27] | +0.15 | +0.05 / -51.8% | +0.12 / -45.8% |
| 32 | latency | tiny B good sets d=0.05 | sub | fallback -> R101 | +0.00 / +0.0% | +0.00 [+0.00, +0.00] | 0.0% | R101 100% | +0.0% | - | - | - | - |
| 64 | energy | cascade MNv3-L->R101 | cascade (cascade escalate=0.15) | routed | +1.21 / +35.7% | +0.90 [+0.32, +1.53] | 83.9% | MNv3-L 84%, R101 16% | +35.5% | +3.72 [+3.33, +4.13] | +3.36 | - | - |
| 64 | energy | r8w2 A kmeans-acc20 | batch (delta=0.025) | routed | -0.94 / +26.3% | -0.69 [-1.12, -0.30] | 30.8% | R101 69%, MNv3-L 31% | +20.7% | +0.21 [-0.18, +0.58] | +0.21 | +0.47 / +6.9% | +0.10 / +6.6% |
| 64 | energy | r8w2 A kmeans-acc20 | sub (delta=0.03) | forced | -0.14 / -30.1% | -1.11 [-1.62, -0.60] | 49.7% | R101 50%, MNv3-L 22%, R18 13%, Shuf 7%, MNv3-S 6% | -31.7% | +1.64 [+1.22, +2.08] | +1.59 | +1.23 / +23.5% | -0.28 / +22.5% |
| 64 | energy | r8w2 A kmeans-acc20 | sub | fallback -> R101 | +0.00 / +0.0% | +0.00 [+0.00, +0.00] | 0.0% | R101 100% | +0.0% | - | - | - | - |
| 64 | energy | r8w2 A spectral-conf10 | batch (delta=0.025) | routed | -0.48 / +15.4% | -0.54 [-0.98, -0.17] | 17.3% | R101 83%, MNv3-L 17% | +11.6% | -0.03 [-0.37, +0.29] | -0.03 | +0.25 / -2.4% | +0.32 / -1.6% |
| 64 | energy | r8w2 A spectral-conf10 | sub (delta=0.02) | forced | -0.01 / -17.5% | -0.37 [-0.79, +0.02] | 28.5% | R101 72%, MNv3-L 13%, R18 10%, Shuf 5% | -21.5% | +0.99 [+0.64, +1.35] | +0.94 | +0.43 / +4.7% | +0.09 / +5.4% |
| 64 | energy | r8w2 A spectral-conf10 | sub | fallback -> R101 | +0.00 / +0.0% | +0.00 [+0.00, +0.00] | 0.0% | R101 100% | +0.0% | - | - | - | - |
| 64 | energy | r8w2 A superclass20 | batch (delta=0.025) | routed | -0.73 / +23.8% | -0.86 [-1.35, -0.46] | 26.3% | R101 74%, MNv3-L 26% | +17.7% | -0.07 [-0.48, +0.31] | -0.09 | +0.39 / +2.5% | +0.13 / +5.5% |
| 64 | energy | r8w2 A superclass20 | sub (delta=0.02) | forced | -0.75 / -36.9% | -0.44 [-0.81, +0.00] | 43.1% | R101 57%, MNv3-L 23%, R18 11%, Shuf 4%, R34 2%, EffB0 2% | -35.0% | +1.45 [+1.04, +1.81] | +1.33 | +0.87 / +17.4% | +0.01 / +16.8% |
| 64 | energy | r8w2 A superclass20 | sub | fallback -> R101 | +0.00 / +0.0% | +0.00 [+0.00, +0.00] | 0.0% | R101 100% | +0.0% | - | - | - | - |
| 64 | energy | r8w2 B good sets d=0 | batch (t=0.37) | routed | -0.86 / +23.3% | -1.08 [-1.62, -0.59] | 35.3% | R101 65%, MNv3-L 23%, EffB0 12% | +23.0% | +0.02 [-0.46, +0.47] | +0.01 | +0.59 / +8.0% | +0.03 / +10.5% |
| 64 | energy | r8w2 B good sets d=0 | sub (t=0.99) | forced | +0.15 / -22.5% | +0.00 [-0.05, +0.05] | 2.0% | R101 98% | -22.5% | +0.12 [+0.07, +0.18] | +0.12 | +0.03 / -16.3% | +0.15 / -19.2% |
| 64 | energy | r8w2 B good sets d=0 | sub | fallback -> R101 | +0.00 / +0.0% | +0.00 [+0.00, +0.00] | 0.0% | R101 100% | +0.0% | - | - | - | - |
| 64 | energy | r8w2 B good sets d=0.02 | batch (t=0.42) | routed | -0.92 / +23.9% | -1.02 [-1.56, -0.49] | 31.4% | R101 69%, MNv3-L 29%, EffB0 2% | +21.0% | -0.09 [-0.58, +0.31] | -0.09 | +0.49 / +7.9% | +0.12 / +7.7% |
| 64 | energy | r8w2 B good sets d=0.02 | sub (t=0.99) | forced | +0.00 / -35.4% | -0.03 [-0.11, +0.05] | 3.6% | R101 96%, EffB0 2% | -35.1% | +0.15 [+0.08, +0.23] | +0.14 | +0.06 / -17.4% | +0.16 / -22.0% |
| 64 | energy | r8w2 B good sets d=0.02 | sub | fallback -> R101 | +0.00 / +0.0% | +0.00 [+0.00, +0.00] | 0.0% | R101 100% | +0.0% | - | - | - | - |
| 64 | energy | r8w2 B good sets d=0.05 | batch (t=0.67) | routed | -0.88 / +24.7% | -1.15 [-1.67, -0.68] | 32.7% | R101 67%, MNv3-L 31%, EffB0 1% | +21.8% | -0.17 [-0.60, +0.25] | -0.18 | +0.54 / +7.3% | +0.12 / +7.3% |
| 64 | energy | r8w2 B good sets d=0.05 | sub (t=0.99) | forced | -0.15 / -59.3% | +0.13 [-0.07, +0.33] | 13.3% | R101 87%, R18 6%, MNv3-L 2%, EffB0 2%, Shuf 1% | -62.7% | +0.78 [+0.58, +0.97] | +0.76 | +0.20 / -4.0% | +0.29 / -8.0% |
| 64 | energy | r8w2 B good sets d=0.05 | sub | fallback -> R101 | +0.00 / +0.0% | +0.00 [+0.00, +0.00] | 0.0% | R101 100% | +0.0% | - | - | - | - |
| 64 | energy | tiny A kmeans-acc20 | batch (delta=0.025) | routed | -0.49 / +19.0% | -0.54 [-0.97, -0.10] | 26.9% | R101 73%, MNv3-L 27% | +20.8% | +0.28 [-0.12, +0.65] | +0.25 | +0.39 / +3.4% | +0.12 / +5.2% |
| 64 | energy | tiny A kmeans-acc20 | sub (delta=0.02) | forced | -0.56 / -26.8% | -0.65 [-1.09, -0.19] | 32.3% | R101 68%, MNv3-L 18%, R18 7%, Shuf 4%, MNv3-S 2% | -32.0% | +0.94 [+0.58, +1.30] | +0.89 | +0.54 / +7.5% | +0.11 / +7.5% |
| 64 | energy | tiny A kmeans-acc20 | sub | fallback -> R101 | +0.00 / +0.0% | +0.00 [+0.00, +0.00] | 0.0% | R101 100% | +0.0% | - | - | - | - |
| 64 | energy | tiny A spectral-conf10 | batch (delta=0.025) | routed | -0.34 / +14.3% | -0.27 [-0.53, +0.00] | 17.3% | R101 83%, MNv3-L 17% | +14.4% | +0.22 [-0.05, +0.48] | +0.24 | +0.25 / -2.4% | +0.32 / -1.6% |
| 64 | energy | tiny A spectral-conf10 | sub (delta=0.025) | forced | -0.71 / -20.1% | -0.43 [-0.88, +0.08] | 33.3% | R101 67%, MNv3-L 18%, R18 10%, MNv3-S 2%, Shuf 2% | -21.3% | +1.11 [+0.74, +1.52] | +1.03 | +0.55 / +7.7% | +0.12 / +8.3% |
| 64 | energy | tiny A spectral-conf10 | sub | fallback -> R101 | +0.00 / +0.0% | +0.00 [+0.00, +0.00] | 0.0% | R101 100% | +0.0% | - | - | - | - |
| 64 | energy | tiny A superclass20 | batch (delta=0.025) | routed | -0.43 / +17.7% | -0.40 [-0.72, -0.06] | 22.4% | R101 78%, MNv3-L 22% | +17.8% | +0.25 [-0.08, +0.56] | +0.26 | +0.31 / +0.4% | +0.22 / +1.6% |
| 64 | energy | tiny A superclass20 | sub (delta=0.02) | forced | -0.45 / -29.2% | -0.40 [-0.78, +0.01] | 33.3% | R101 67%, MNv3-L 20%, R18 8%, Shuf 3%, EffB0 1% | -27.4% | +1.04 [+0.68, +1.42] | +0.92 | +0.55 / +7.6% | +0.12 / +8.3% |
| 64 | energy | tiny A superclass20 | sub | fallback -> R101 | +0.00 / +0.0% | +0.00 [+0.00, +0.00] | 0.0% | R101 100% | +0.0% | - | - | - | - |
| 64 | energy | tiny B good sets d=0 | batch (t=0.36) | routed | -0.83 / +26.1% | -0.96 [-1.52, -0.40] | 34.0% | R101 66%, MNv3-L 22%, EffB0 12% | +24.8% | +0.08 [-0.38, +0.51] | +0.09 | +0.59 / +7.1% | +0.10 / +9.0% |
| 64 | energy | tiny B good sets d=0 | sub (t=0.99) | routed | +0.05 / +0.8% | +0.00 [+0.00, +0.00] | 0.1% | R101 100% | +1.9% | +0.00 [+0.00, +0.00] | +0.00 | +0.01 / -19.5% | -0.03 / -4.8% |
| 64 | energy | tiny B good sets d=0.02 | batch (t=0.42) | routed | -0.91 / +28.0% | -1.10 [-1.64, -0.58] | 31.4% | R101 69%, MNv3-L 30%, EffB0 1% | +23.8% | -0.16 [-0.58, +0.24] | -0.18 | +0.49 / +7.9% | +0.12 / +7.7% |
| 64 | energy | tiny B good sets d=0.02 | sub (t=0.99) | forced | +0.00 / -0.2% | +0.01 [-0.02, +0.05] | 0.4% | R101 100% | -2.3% | +0.03 [-0.00, +0.06] | +0.02 | +0.01 / -19.3% | +0.00 / -8.0% |
| 64 | energy | tiny B good sets d=0.02 | sub | fallback -> R101 | +0.00 / +0.0% | +0.00 [+0.00, +0.00] | 0.0% | R101 100% | +0.0% | - | - | - | - |
| 64 | energy | tiny B good sets d=0.05 | batch (t=0.66) | routed | -0.60 / +20.5% | -0.69 [-1.19, -0.24] | 23.7% | R101 76%, MNv3-L 24% | +18.7% | -0.00 [-0.42, +0.40] | +0.00 | +0.33 / +0.3% | +0.19 / +3.0% |
| 64 | energy | tiny B good sets d=0.05 | sub (t=0.99) | forced | +0.00 / -14.8% | +0.05 [-0.06, +0.15] | 2.7% | R101 97%, R18 2% | -15.7% | +0.18 [+0.07, +0.28] | +0.17 | +0.05 / -16.6% | +0.12 / -19.7% |
| 64 | energy | tiny B good sets d=0.05 | sub | fallback -> R101 | +0.00 / +0.0% | +0.00 [+0.00, +0.00] | 0.0% | R101 100% | +0.0% | - | - | - | - |
| 64 | latency | cascade MNv3-L->R101 | cascade (cascade escalate=0.4) | routed | +1.50 / +20.2% | +1.70 [+1.39, +2.04] | 59.3% | MNv3-L 59%, R101 41% | +20.5% | +3.95 [+3.59, +4.30] | +3.44 | - | - |
| 64 | latency | r8w2 A kmeans-acc20 | batch (delta=0.025) | routed | -0.94 / +23.3% | -0.69 [-1.08, -0.30] | 30.8% | R101 69%, MNv3-L 31% | +17.1% | +0.21 [-0.18, +0.57] | +0.21 | +0.47 / -0.9% | +0.10 / -7.6% |
| 64 | latency | r8w2 A kmeans-acc20 | sub (delta=0.03) | forced | -0.45 / -45.2% | -1.02 [-1.51, -0.51] | 49.7% | R101 50%, MNv3-L 22%, R18 20%, MNv3-S 6% | -46.3% | +1.47 [+1.04, +1.87] | +1.40 | +1.23 / +15.3% | -0.28 / +10.8% |
| 64 | latency | r8w2 A kmeans-acc20 | sub | fallback -> R101 | +0.00 / +0.0% | +0.00 [+0.00, +0.00] | 0.0% | R101 100% | +0.0% | - | - | - | - |
| 64 | latency | r8w2 A spectral-conf10 | batch (delta=0.025) | routed | -0.48 / +11.3% | -0.54 [-0.93, -0.19] | 17.3% | R101 83%, MNv3-L 17% | +7.1% | -0.03 [-0.39, +0.28] | -0.03 | +0.25 / -10.3% | +0.32 / -18.0% |
| 64 | latency | r8w2 A spectral-conf10 | sub (delta=0.02) | forced | -0.16 / -20.7% | -0.30 [-0.70, +0.12] | 28.5% | R101 72%, R18 15%, MNv3-L 13% | -27.0% | +0.85 [+0.49, +1.22] | +0.82 | +0.43 / -2.7% | +0.09 / -9.7% |
| 64 | latency | r8w2 A spectral-conf10 | sub | fallback -> R101 | +0.00 / +0.0% | +0.00 [+0.00, +0.00] | 0.0% | R101 100% | +0.0% | - | - | - | - |
| 64 | latency | r8w2 A superclass20 | batch (delta=0.025) | routed | -0.73 / +20.6% | -0.86 [-1.31, -0.43] | 26.3% | R101 74%, MNv3-L 26% | +13.8% | -0.07 [-0.47, +0.30] | -0.09 | +0.39 / -4.0% | +0.13 / -10.0% |
| 64 | latency | r8w2 A superclass20 | sub (delta=0.02) | forced | -0.96 / -46.8% | -0.39 [-0.83, +0.07] | 43.1% | R101 57%, MNv3-L 23%, R18 16%, R34 2%, EffB0 2% | -44.7% | +1.30 [+0.90, +1.73] | +1.22 | +0.87 / +9.1% | +0.01 / +3.3% |
| 64 | latency | r8w2 A superclass20 | sub | fallback -> R101 | +0.00 / +0.0% | +0.00 [+0.00, +0.00] | 0.0% | R101 100% | +0.0% | - | - | - | - |
| 64 | latency | r8w2 B good sets d=0 | batch (t=0.37) | routed | -0.86 / +19.4% | -1.08 [-1.61, -0.58] | 35.3% | R101 65%, MNv3-L 23%, EffB0 12% | +19.1% | +0.02 [-0.42, +0.46] | +0.01 | +0.59 / +2.2% | +0.03 / -3.5% |
| 64 | latency | r8w2 B good sets d=0 | sub (t=0.99) | forced | +0.15 / -34.8% | +0.00 [-0.05, +0.06] | 2.0% | R101 98% | -35.6% | +0.12 [+0.07, +0.18] | +0.12 | +0.03 / -28.1% | +0.15 / -27.7% |
| 64 | latency | r8w2 B good sets d=0 | sub | fallback -> R101 | +0.00 / +0.0% | +0.00 [+0.00, +0.00] | 0.0% | R101 100% | +0.0% | - | - | - | - |
| 64 | latency | r8w2 B good sets d=0.02 | batch (t=0.42) | routed | -0.92 / +20.6% | -1.02 [-1.56, -0.53] | 31.4% | R101 69%, MNv3-L 29%, EffB0 2% | +17.4% | -0.09 [-0.56, +0.35] | -0.09 | +0.49 / -0.5% | +0.12 / -6.8% |
| 64 | latency | r8w2 B good sets d=0.02 | sub (t=0.99) | forced | +0.00 / -48.1% | -0.03 [-0.11, +0.05] | 3.6% | R101 96%, EffB0 2% | -48.5% | +0.15 [+0.08, +0.24] | +0.14 | +0.06 / -25.9% | +0.16 / -28.0% |
| 64 | latency | r8w2 B good sets d=0.02 | sub | fallback -> R101 | +0.00 / +0.0% | +0.00 [+0.00, +0.00] | 0.0% | R101 100% | +0.0% | - | - | - | - |
| 64 | latency | r8w2 B good sets d=0.05 | batch (t=0.67) | routed | -0.88 / +21.5% | -1.15 [-1.66, -0.70] | 32.7% | R101 67%, MNv3-L 31%, EffB0 1% | +18.4% | -0.17 [-0.61, +0.29] | -0.18 | +0.54 / +0.3% | +0.12 / -5.2% |
| 64 | latency | r8w2 B good sets d=0.05 | sub (t=0.99) | forced | -0.05 / -67.5% | +0.09 [-0.10, +0.30] | 13.3% | R101 87%, R18 7%, MNv3-L 2%, EffB0 2% | -75.1% | +0.70 [+0.51, +0.89] | +0.67 | +0.20 / -13.0% | +0.29 / -21.1% |
| 64 | latency | r8w2 B good sets d=0.05 | sub | fallback -> R101 | +0.00 / +0.0% | +0.00 [+0.00, +0.00] | 0.0% | R101 100% | +0.0% | - | - | - | - |
| 64 | latency | tiny A kmeans-acc20 | batch (delta=0.025) | routed | -0.49 / +14.1% | -0.54 [-1.01, -0.11] | 26.9% | R101 73%, MNv3-L 27% | +16.1% | +0.28 [-0.14, +0.66] | +0.25 | +0.39 / -3.7% | +0.12 / -9.8% |
| 64 | latency | tiny A kmeans-acc20 | sub (delta=0.02) | forced | -0.51 / -39.4% | -0.59 [-1.00, -0.18] | 32.3% | R101 68%, MNv3-L 18%, R18 11%, MNv3-S 2% | -46.8% | +0.86 [+0.50, +1.25] | +0.79 | +0.54 / +0.1% | +0.11 / -5.5% |
| 64 | latency | tiny A kmeans-acc20 | sub | fallback -> R101 | +0.00 / +0.0% | +0.00 [+0.00, +0.00] | 0.0% | R101 100% | +0.0% | - | - | - | - |
| 64 | latency | tiny A spectral-conf10 | batch (delta=0.025) | routed | -0.34 / +8.9% | -0.27 [-0.56, -0.02] | 17.3% | R101 83%, MNv3-L 17% | +9.0% | +0.22 [-0.04, +0.49] | +0.24 | +0.25 / -10.3% | +0.32 / -18.0% |
| 64 | latency | tiny A spectral-conf10 | sub (delta=0.02) | forced | -0.85 / -28.5% | -0.20 [-0.57, +0.17] | 26.9% | R101 73%, MNv3-L 14%, R18 13% | -30.3% | +0.84 [+0.49, +1.18] | +0.81 | +0.39 / -3.7% | +0.12 / -9.8% |
| 64 | latency | tiny A spectral-conf10 | sub | fallback -> R101 | +0.00 / +0.0% | +0.00 [+0.00, +0.00] | 0.0% | R101 100% | +0.0% | - | - | - | - |
| 64 | latency | tiny A superclass20 | batch (delta=0.025) | routed | -0.43 / +12.7% | -0.40 [-0.73, -0.08] | 22.4% | R101 78%, MNv3-L 22% | +12.8% | +0.25 [-0.07, +0.59] | +0.26 | +0.31 / -6.9% | +0.22 / -13.2% |
| 64 | latency | tiny A superclass20 | sub (delta=0.02) | forced | -0.75 / -40.9% | -0.36 [-0.77, +0.05] | 33.3% | R101 67%, MNv3-L 20%, R18 12%, EffB0 1% | -37.9% | +0.93 [+0.59, +1.30] | +0.83 | +0.55 / +0.8% | +0.12 / -4.9% |
| 64 | latency | tiny A superclass20 | sub | fallback -> R101 | +0.00 / +0.0% | +0.00 [+0.00, +0.00] | 0.0% | R101 100% | +0.0% | - | - | - | - |
| 64 | latency | tiny B good sets d=0 | batch (t=0.36) | routed | -0.83 / +21.3% | -0.96 [-1.50, -0.43] | 34.0% | R101 66%, MNv3-L 22%, EffB0 12% | +20.1% | +0.08 [-0.37, +0.56] | +0.09 | +0.59 / +1.4% | +0.10 / -4.7% |
| 64 | latency | tiny B good sets d=0 | sub (t=0.99) | forced | +0.05 / -5.9% | +0.00 [+0.00, +0.00] | 0.1% | R101 100% | -4.8% | +0.00 [+0.00, +0.00] | +0.00 | +0.01 / -29.6% | -0.03 / -10.7% |
| 64 | latency | tiny B good sets d=0 | sub | fallback -> R101 | +0.00 / +0.0% | +0.00 [+0.00, +0.00] | 0.0% | R101 100% | +0.0% | - | - | - | - |
| 64 | latency | tiny B good sets d=0.02 | batch (t=0.42) | routed | -0.91 / +24.1% | -1.10 [-1.67, -0.59] | 31.4% | R101 69%, MNv3-L 30%, EffB0 1% | +19.4% | -0.16 [-0.61, +0.27] | -0.18 | +0.49 / -0.5% | +0.12 / -6.8% |
| 64 | latency | tiny B good sets d=0.02 | sub (t=0.99) | forced | +0.00 / -8.9% | +0.01 [-0.02, +0.05] | 0.4% | R101 100% | -10.7% | +0.03 [-0.00, +0.06] | +0.02 | +0.01 / -29.6% | +0.00 / -14.1% |
| 64 | latency | tiny B good sets d=0.02 | sub | fallback -> R101 | +0.00 / +0.0% | +0.00 [+0.00, +0.00] | 0.0% | R101 100% | +0.0% | - | - | - | - |
| 64 | latency | tiny B good sets d=0.05 | batch (t=0.66) | routed | -0.60 / +15.8% | -0.69 [-1.19, -0.26] | 23.7% | R101 76%, MNv3-L 24% | +13.8% | -0.00 [-0.42, +0.40] | +0.00 | +0.33 / -6.1% | +0.19 / -12.5% |
| 64 | latency | tiny B good sets d=0.05 | sub (t=0.99) | forced | +0.00 / -22.8% | +0.05 [-0.05, +0.15] | 2.7% | R101 97%, R18 2% | -24.9% | +0.17 [+0.07, +0.28] | +0.17 | +0.05 / -27.1% | +0.12 / -28.4% |
| 64 | latency | tiny B good sets d=0.05 | sub | fallback -> R101 | +0.00 / +0.0% | +0.00 [+0.00, +0.00] | 0.0% | R101 100% | +0.0% | - | - | - | - |
| 128 | energy | cascade MNv3-L->R101 | cascade (cascade escalate=0.05) | routed | -0.99 / +61.6% | -1.26 [-2.10, -0.50] | 94.9% | MNv3-L 95%, R101 5% | +60.8% | +1.65 [+1.37, +1.95] | +1.49 | - | - |
| 128 | energy | r8w2 A kmeans-acc20 | batch (delta=0.025) | routed | -0.77 / +22.1% | -0.63 [-1.14, -0.11] | 28.2% | R101 72%, MNv3-L 28% | +20.2% | +0.19 [-0.28, +0.65] | +0.19 | +0.43 / +12.0% | +0.14 / +13.8% |
| 128 | energy | r8w2 A kmeans-acc20 | sub (delta=0.035) | routed | -0.65 / +6.0% | -1.20 [-1.78, -0.63] | 56.0% | R101 44%, MNv3-L 40%, MNv3-S 8%, Shuf 7%, R50 1% | +4.6% | +1.63 [+1.14, +2.11] | +1.57 | +1.48 / +39.4% | -0.37 / +34.1% |
| 128 | energy | r8w2 A spectral-conf10 | batch (delta=0.025) | routed | -0.29 / +9.2% | -0.25 [-0.75, +0.10] | 9.0% | R101 91%, MNv3-L 9% | +4.4% | +0.04 [-0.43, +0.36] | +0.01 | +0.15 / -6.1% | +0.24 / -3.4% |
| 128 | energy | r8w2 A spectral-conf10 | sub (delta=0.02) | routed | -0.08 / +2.5% | -0.25 [-0.72, +0.19] | 28.5% | R101 72%, MNv3-L 20%, Shuf 5%, R18 3% | -3.0% | +0.98 [+0.65, +1.38] | +0.91 | +0.43 / +12.7% | +0.10 / +13.9% |
| 128 | energy | r8w2 A superclass20 | batch (delta=0.025) | routed | -0.58 / +18.4% | -0.46 [-0.99, -0.05] | 19.2% | R101 81%, MNv3-L 19% | +12.8% | +0.13 [-0.33, +0.56] | +0.10 | +0.30 / +4.8% | +0.28 / +3.7% |
| 128 | energy | r8w2 A superclass20 | sub (delta=0.015) | forced | -0.19 / -8.2% | -0.11 [-0.56, +0.36] | 36.5% | R101 63%, MNv3-L 27%, Shuf 4%, EffB0 4%, R34 2% | -8.6% | +1.35 [+0.99, +1.67] | +1.23 | +0.61 / +18.8% | +0.00 / +20.1% |
| 128 | energy | r8w2 A superclass20 | sub | fallback -> R101 | +0.00 / +0.0% | +0.00 [+0.00, +0.00] | 0.0% | R101 100% | +0.0% | - | - | - | - |
| 128 | energy | r8w2 B good sets d=0 | batch (t=0.36) | routed | -0.91 / +23.9% | -0.71 [-1.38, -0.17] | 38.5% | R101 62%, EffB0 22%, MNv3-L 17% | +25.9% | +0.54 [-0.02, +1.04] | +0.51 | +0.70 / +21.2% | +0.03 / +20.2% |
| 128 | energy | r8w2 B good sets d=0 | sub (t=0.43) | forced | -0.87 / -21.9% | -1.26 [-1.78, -0.74] | 47.2% | R101 53%, MNv3-L 24%, MNv3-S 7%, EffB0 6%, R18 4%, Shuf 3%, R50 2%, R34 1% | -23.6% | +1.20 [+0.76, +1.58] | +1.11 | +1.01 / +26.2% | -0.22 / +23.1% |
| 128 | energy | r8w2 B good sets d=0 | sub | fallback -> R101 | +0.00 / +0.0% | +0.00 [+0.00, +0.00] | 0.0% | R101 100% | +0.0% | - | - | - | - |
| 128 | energy | r8w2 B good sets d=0.02 | batch (t=0.42) | routed | -0.72 / +19.6% | -0.26 [-0.63, +0.04] | 20.5% | R101 79%, MNv3-L 19%, EffB0 1% | +13.7% | +0.36 [+0.03, +0.67] | +0.34 | +0.31 / +7.4% | +0.26 / +5.7% |
| 128 | energy | r8w2 B good sets d=0.02 | sub (t=0.71) | forced | -0.96 / -26.8% | -0.19 [-0.63, +0.26] | 34.3% | R101 66%, MNv3-L 17%, EffB0 4%, R18 4%, MNv3-S 3%, Shuf 3%, R34 2%, R50 1% | -29.6% | +1.53 [+1.18, +1.96] | +1.42 | +0.59 / +19.0% | +0.10 / +17.9% |
| 128 | energy | r8w2 B good sets d=0.02 | sub | fallback -> R101 | +0.00 / +0.0% | +0.00 [+0.00, +0.00] | 0.0% | R101 100% | +0.0% | - | - | - | - |
| 128 | energy | r8w2 B good sets d=0.05 | batch (t=0.67) | routed | -0.75 / +22.4% | -0.62 [-1.09, -0.16] | 25.6% | R101 74%, MNv3-L 26% | +18.1% | +0.14 [-0.32, +0.61] | +0.12 | +0.38 / +11.0% | +0.14 / +11.6% |
| 128 | energy | r8w2 B good sets d=0.05 | sub (t=0.9) | forced | -0.83 / -28.1% | -0.13 [-0.57, +0.33] | 40.9% | R101 59%, MNv3-L 21%, Shuf 6%, EffB0 4%, MNv3-S 3%, R18 3%, R50 2%, R34 2% | -26.0% | +1.85 [+1.50, +2.19] | +1.79 | +0.82 / +22.9% | +0.03 / +22.6% |
| 128 | energy | r8w2 B good sets d=0.05 | sub | fallback -> R101 | +0.00 / +0.0% | +0.00 [+0.00, +0.00] | 0.0% | R101 100% | +0.0% | - | - | - | - |
| 128 | energy | tiny A kmeans-acc20 | batch (delta=0.025) | routed | -0.40 / +13.0% | -0.51 [-0.94, -0.13] | 25.6% | R101 74%, MNv3-L 26% | +21.3% | +0.23 [-0.25, +0.67] | +0.23 | +0.38 / +11.0% | +0.14 / +11.6% |
| 128 | energy | tiny A kmeans-acc20 | sub (delta=0.02) | forced | -0.44 / -0.7% | -0.60 [-1.10, -0.11] | 32.3% | R101 68%, MNv3-L 25%, Shuf 4%, MNv3-S 2% | -4.6% | +0.84 [+0.44, +1.25] | +0.75 | +0.54 / +17.7% | +0.12 / +15.9% |
| 128 | energy | tiny A kmeans-acc20 | sub | fallback -> R101 | +0.00 / +0.0% | +0.00 [+0.00, +0.00] | 0.0% | R101 100% | +0.0% | - | - | - | - |
| 128 | energy | tiny A spectral-conf10 | batch (delta=0.025) | routed | -0.20 / +7.1% | -0.25 [-0.62, +0.02] | 7.7% | R101 92%, MNv3-L 8% | +6.5% | -0.01 [-0.39, +0.27] | -0.03 | +0.11 / -7.8% | +0.21 / -5.3% |
| 128 | energy | tiny A spectral-conf10 | sub (delta=0.025) | routed | -0.69 / +2.0% | -0.30 [-0.81, +0.19] | 33.3% | R101 67%, MNv3-L 29%, MNv3-S 2%, Shuf 2% | +1.4% | +1.05 [+0.66, +1.45] | +0.98 | +0.55 / +18.0% | +0.13 / +16.6% |
| 128 | energy | tiny A superclass20 | batch (delta=0.025) | routed | -0.32 / +11.3% | -0.37 [-0.73, -0.05] | 11.5% | R101 88%, MNv3-L 12% | +9.7% | -0.03 [-0.41, +0.28] | -0.04 | +0.20 / -5.1% | +0.28 / -2.2% |
| 128 | energy | tiny A superclass20 | sub (delta=0.02) | forced | -0.34 / -4.1% | -0.22 [-0.70, +0.24] | 33.3% | R101 67%, MNv3-L 27%, Shuf 3%, R18 1%, EffB0 1% | -2.6% | +1.08 [+0.71, +1.46] | +1.01 | +0.55 / +18.0% | +0.13 / +16.6% |
| 128 | energy | tiny A superclass20 | sub | fallback -> R101 | +0.00 / +0.0% | +0.00 [+0.00, +0.00] | 0.0% | R101 100% | +0.0% | - | - | - | - |
| 128 | energy | tiny B good sets d=0 | batch (t=0.36) | routed | -0.64 / +21.5% | -0.53 [-1.01, -0.13] | 24.4% | R101 76%, EffB0 19%, MNv3-L 5% | +17.8% | +0.28 [-0.19, +0.67] | +0.27 | +0.33 / +8.8% | +0.18 / +10.2% |
| 128 | energy | tiny B good sets d=0 | sub (t=0.99) | forced | +0.05 / -2.0% | +0.00 [+0.00, +0.00] | 0.1% | R101 100% | -0.8% | +0.00 [+0.00, +0.00] | +0.00 | +0.01 / -16.3% | -0.03 / -8.3% |
| 128 | energy | tiny B good sets d=0 | sub | fallback -> R101 | +0.00 / +0.0% | +0.00 [+0.00, +0.00] | 0.0% | R101 100% | +0.0% | - | - | - | - |
| 128 | energy | tiny B good sets d=0.02 | batch (t=0.42) | routed | -0.81 / +26.3% | -0.63 [-1.15, -0.20] | 25.6% | R101 74%, MNv3-L 23%, EffB0 3% | +21.0% | +0.14 [-0.32, +0.56] | +0.13 | +0.38 / +11.0% | +0.14 / +11.6% |
| 128 | energy | tiny B good sets d=0.02 | sub (t=0.99) | forced | +0.00 / -3.4% | +0.01 [-0.02, +0.05] | 0.4% | R101 100% | -5.8% | +0.03 [-0.00, +0.06] | +0.02 | +0.01 / -16.3% | +0.00 / -10.8% |
| 128 | energy | tiny B good sets d=0.02 | sub | fallback -> R101 | +0.00 / +0.0% | +0.00 [+0.00, +0.00] | 0.0% | R101 100% | +0.0% | - | - | - | - |
| 128 | energy | tiny B good sets d=0.05 | batch (t=0.65) | routed | -0.95 / +32.0% | -1.18 [-1.75, -0.66] | 43.6% | R101 56%, MNv3-L 44% | +36.1% | +0.13 [-0.41, +0.67] | +0.08 | +0.89 / +22.8% | +0.02 / +20.9% |
| 128 | energy | tiny B good sets d=0.05 | sub (t=0.99) | forced | +0.05 / -16.3% | +0.02 [-0.07, +0.11] | 2.7% | R101 97%, MNv3-L 2% | -18.9% | +0.13 [+0.04, +0.23] | +0.12 | +0.05 / -15.3% | +0.14 / -16.4% |
| 128 | energy | tiny B good sets d=0.05 | sub | fallback -> R101 | +0.00 / +0.0% | +0.00 [+0.00, +0.00] | 0.0% | R101 100% | +0.0% | - | - | - | - |
| 128 | latency | cascade MNv3-L->R101 | cascade (cascade escalate=0.2) | routed | +1.76 / +55.3% | +1.60 [+0.98, +2.27] | 78.6% | MNv3-L 79%, R101 21% | +54.9% | +4.32 [+3.86, +4.79] | +3.89 | - | - |
| 128 | latency | r8w2 A kmeans-acc20 | batch (delta=0.025) | routed | -0.77 / +22.5% | -0.63 [-1.17, -0.11] | 28.2% | R101 72%, MNv3-L 28% | +20.7% | +0.19 [-0.28, +0.66] | +0.19 | +0.43 / +10.4% | +0.14 / +7.1% |
| 128 | latency | r8w2 A kmeans-acc20 | sub (delta=0.035) | forced | -0.65 / -17.1% | -1.20 [-1.81, -0.60] | 56.0% | R101 44%, MNv3-L 40%, MNv3-S 8%, Shuf 7%, R50 1% | -17.9% | +1.63 [+1.14, +2.12] | +1.57 | +1.48 / +36.0% | -0.37 / +35.0% |
| 128 | latency | r8w2 A kmeans-acc20 | sub | fallback -> R101 | +0.00 / +0.0% | +0.00 [+0.00, +0.00] | 0.0% | R101 100% | +0.0% | - | - | - | - |
| 128 | latency | r8w2 A spectral-conf10 | batch (delta=0.025) | routed | -0.29 / +9.8% | -0.25 [-0.76, +0.07] | 9.0% | R101 91%, MNv3-L 9% | +4.9% | +0.04 [-0.37, +0.37] | +0.01 | +0.15 / -6.9% | +0.24 / -10.0% |
| 128 | latency | r8w2 A spectral-conf10 | sub (delta=0.02) | forced | -0.08 / -14.3% | -0.25 [-0.67, +0.21] | 28.5% | R101 72%, MNv3-L 20%, Shuf 5%, R18 3% | -20.4% | +0.98 [+0.59, +1.33] | +0.91 | +0.43 / +10.5% | +0.10 / +7.3% |
| 128 | latency | r8w2 A spectral-conf10 | sub | fallback -> R101 | +0.00 / +0.0% | +0.00 [+0.00, +0.00] | 0.0% | R101 100% | +0.0% | - | - | - | - |
| 128 | latency | r8w2 A superclass20 | batch (delta=0.025) | routed | -0.58 / +18.9% | -0.46 [-1.03, -0.04] | 19.2% | R101 81%, MNv3-L 19% | +13.4% | +0.13 [-0.31, +0.55] | +0.10 | +0.30 / +1.9% | +0.28 / -1.8% |
| 128 | latency | r8w2 A superclass20 | sub (delta=0.02) | forced | -0.74 / -24.6% | -0.28 [-0.77, +0.24] | 43.2% | R101 57%, MNv3-L 31%, Shuf 4%, R18 3%, R34 2%, EffB0 2% | -24.3% | +1.44 [+1.07, +1.81] | +1.33 | +0.87 / +22.9% | +0.01 / +18.7% |
| 128 | latency | r8w2 A superclass20 | sub | fallback -> R101 | +0.00 / +0.0% | +0.00 [+0.00, +0.00] | 0.0% | R101 100% | +0.0% | - | - | - | - |
| 128 | latency | r8w2 B good sets d=0 | batch (t=0.36) | routed | -0.91 / +24.7% | -0.71 [-1.30, -0.15] | 38.5% | R101 62%, EffB0 22%, MNv3-L 17% | +26.8% | +0.54 [-0.00, +1.05] | +0.51 | +0.70 / +18.7% | +0.03 / +15.6% |
| 128 | latency | r8w2 B good sets d=0 | sub (t=0.99) | forced | +0.15 / -29.6% | +0.00 [-0.06, +0.06] | 2.0% | R101 98% | -32.2% | +0.12 [+0.07, +0.18] | +0.10 | +0.03 / -15.4% | +0.15 / -16.1% |
| 128 | latency | r8w2 B good sets d=0 | sub | fallback -> R101 | +0.00 / +0.0% | +0.00 [+0.00, +0.00] | 0.0% | R101 100% | +0.0% | - | - | - | - |
| 128 | latency | r8w2 B good sets d=0.02 | batch (t=0.42) | routed | -0.72 / +20.2% | -0.26 [-0.58, +0.07] | 20.5% | R101 79%, MNv3-L 19%, EffB0 1% | +14.3% | +0.36 [-0.00, +0.66] | +0.34 | +0.31 / +2.9% | +0.26 / -0.9% |
| 128 | latency | r8w2 B good sets d=0.02 | sub (t=0.99) | forced | +0.01 / -38.3% | -0.03 [-0.12, +0.07] | 3.6% | R101 96%, EffB0 2%, MNv3-L 1% | -39.4% | +0.15 [+0.06, +0.24] | +0.12 | +0.06 / -14.1% | +0.17 / -15.9% |
| 128 | latency | r8w2 B good sets d=0.02 | sub | fallback -> R101 | +0.00 / +0.0% | +0.00 [+0.00, +0.00] | 0.0% | R101 100% | +0.0% | - | - | - | - |
| 128 | latency | r8w2 B good sets d=0.05 | batch (t=0.67) | routed | -0.75 / +22.9% | -0.62 [-1.09, -0.17] | 25.6% | R101 74%, MNv3-L 26% | +18.6% | +0.14 [-0.32, +0.56] | +0.12 | +0.38 / +7.9% | +0.14 / +4.8% |
| 128 | latency | r8w2 B good sets d=0.05 | sub (t=0.9) | forced | -0.83 / -56.7% | -0.13 [-0.55, +0.31] | 40.9% | R101 59%, MNv3-L 21%, Shuf 6%, EffB0 4%, MNv3-S 3%, R18 3%, R50 2%, R34 2% | -54.3% | +1.85 [+1.50, +2.19] | +1.79 | +0.82 / +21.5% | +0.03 / +17.3% |
| 128 | latency | r8w2 B good sets d=0.05 | sub | fallback -> R101 | +0.00 / +0.0% | +0.00 [+0.00, +0.00] | 0.0% | R101 100% | +0.0% | - | - | - | - |
| 128 | latency | tiny A kmeans-acc20 | batch (delta=0.025) | routed | -0.40 / +11.2% | -0.51 [-0.96, -0.13] | 25.6% | R101 74%, MNv3-L 26% | +19.5% | +0.23 [-0.18, +0.63] | +0.23 | +0.38 / +7.9% | +0.14 / +4.8% |
| 128 | latency | tiny A kmeans-acc20 | sub (delta=0.03) | forced | -0.75 / -21.2% | -0.86 [-1.42, -0.35] | 47.0% | R101 53%, MNv3-L 37%, Shuf 5%, MNv3-S 3% | -22.8% | +1.16 [+0.73, +1.59] | +1.09 | +0.99 / +26.8% | -0.22 / +24.0% |
| 128 | latency | tiny A kmeans-acc20 | sub | fallback -> R101 | +0.00 / +0.0% | +0.00 [+0.00, +0.00] | 0.0% | R101 100% | +0.0% | - | - | - | - |
| 128 | latency | tiny A spectral-conf10 | batch (delta=0.025) | routed | -0.20 / +5.4% | -0.25 [-0.61, +0.02] | 7.7% | R101 92%, MNv3-L 8% | +4.7% | -0.01 [-0.35, +0.26] | -0.03 | +0.11 / -8.0% | +0.21 / -11.8% |
| 128 | latency | tiny A spectral-conf10 | sub (delta=0.025) | forced | -0.69 / -20.8% | -0.30 [-0.79, +0.15] | 33.3% | R101 67%, MNv3-L 29%, MNv3-S 2%, Shuf 2% | -21.8% | +1.05 [+0.70, +1.44] | +0.98 | +0.55 / +14.3% | +0.13 / +12.1% |
| 128 | latency | tiny A spectral-conf10 | sub | fallback -> R101 | +0.00 / +0.0% | +0.00 [+0.00, +0.00] | 0.0% | R101 100% | +0.0% | - | - | - | - |
| 128 | latency | tiny A superclass20 | batch (delta=0.025) | routed | -0.32 / +9.5% | -0.37 [-0.80, -0.06] | 11.5% | R101 88%, MNv3-L 12% | +7.9% | -0.03 [-0.41, +0.29] | -0.04 | +0.20 / -4.0% | +0.28 / -8.3% |
| 128 | latency | tiny A superclass20 | sub (delta=0.02) | forced | -0.34 / -27.4% | -0.22 [-0.75, +0.25] | 33.3% | R101 67%, MNv3-L 27%, Shuf 3%, R18 1%, EffB0 1% | -24.7% | +1.08 [+0.72, +1.43] | +1.01 | +0.55 / +14.3% | +0.13 / +12.2% |
| 128 | latency | tiny A superclass20 | sub | fallback -> R101 | +0.00 / +0.0% | +0.00 [+0.00, +0.00] | 0.0% | R101 100% | +0.0% | - | - | - | - |
| 128 | latency | tiny B good sets d=0 | batch (t=0.36) | routed | -0.64 / +20.0% | -0.53 [-1.01, -0.12] | 24.4% | R101 76%, EffB0 19%, MNv3-L 5% | +16.3% | +0.28 [-0.16, +0.69] | +0.27 | +0.33 / +5.9% | +0.18 / +3.0% |
| 128 | latency | tiny B good sets d=0 | sub (t=0.99) | forced | +0.05 / -3.6% | +0.00 [+0.00, +0.00] | 0.1% | R101 100% | -2.5% | +0.00 [+0.00, +0.00] | +0.00 | +0.01 / -16.9% | -0.03 / -6.8% |
| 128 | latency | tiny B good sets d=0 | sub | fallback -> R101 | +0.00 / +0.0% | +0.00 [+0.00, +0.00] | 0.0% | R101 100% | +0.0% | - | - | - | - |
| 128 | latency | tiny B good sets d=0.02 | batch (t=0.42) | routed | -0.81 / +24.4% | -0.63 [-1.11, -0.18] | 25.6% | R101 74%, MNv3-L 23%, EffB0 3% | +19.2% | +0.14 [-0.31, +0.56] | +0.13 | +0.38 / +7.9% | +0.14 / +4.8% |
| 128 | latency | tiny B good sets d=0.02 | sub (t=0.99) | forced | +0.00 / -6.5% | +0.01 [-0.02, +0.04] | 0.4% | R101 100% | -8.6% | +0.03 [-0.01, +0.06] | +0.02 | +0.01 / -16.8% | +0.00 / -9.3% |
| 128 | latency | tiny B good sets d=0.02 | sub | fallback -> R101 | +0.00 / +0.0% | +0.00 [+0.00, +0.00] | 0.0% | R101 100% | +0.0% | - | - | - | - |
| 128 | latency | tiny B good sets d=0.05 | batch (t=0.65) | routed | -0.95 / +30.1% | -1.18 [-1.80, -0.62] | 43.6% | R101 56%, MNv3-L 44% | +34.2% | +0.13 [-0.35, +0.64] | +0.08 | +0.89 / +23.3% | +0.02 / +19.2% |
| 128 | latency | tiny B good sets d=0.05 | sub (t=0.99) | forced | +0.05 / -21.6% | +0.02 [-0.08, +0.12] | 2.7% | R101 97%, MNv3-L 2% | -26.4% | +0.13 [+0.03, +0.23] | +0.12 | +0.05 / -14.9% | +0.14 / -16.9% |
| 128 | latency | tiny B good sets d=0.05 | sub | fallback -> R101 | +0.00 / +0.0% | +0.00 [+0.00, +0.00] | 0.0% | R101 100% | +0.0% | - | - | - | - |
