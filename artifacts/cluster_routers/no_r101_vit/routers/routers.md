# Cluster routers (Design A / B) on the PC: calibration locks and test follow-up

PC (RTX 2060) cost model (predicted, not timed). Heads trained on development 8k (15% held out for early stopping); policies locked on router_calibration 2k (cheapest within 1 pp of MobileViT-S (ref), fixed classifiers compete, fallback reported as fallback); test 10k is a follow-up comparison (seen before). Only accuracy, latency and energy are reported.

SUMMARY_PLACEHOLDER

## Heads

| backbone | head | detail |
|---|---|---|
| r8w2 | B good sets d=0 | good classes per model: R18 31, R34 43, R50 48, MNv3-S 3, MNv3-L 57, EffB0 50, Shuf 12; best epoch 40 |
| r8w2 | B good sets d=0.02 | good classes per model: R18 43, R34 53, R50 59, MNv3-S 7, MNv3-L 70, EffB0 64, Shuf 18; best epoch 46 |
| r8w2 | B good sets d=0.05 | good classes per model: R18 74, R34 79, R50 86, MNv3-S 28, MNv3-L 92, EffB0 87, Shuf 41; best epoch 49 |
| r8w2 | A superclass20 | K=20, cluster accuracy on calibration 69.3%; best epoch 41 |
| r8w2 | A kmeans-acc20 | K=20, cluster accuracy on calibration 55.7%; best epoch 55 |
| r8w2 | A spectral-conf10 | K=10, cluster accuracy on calibration 79.1%; best epoch 55 |
| tiny | B good sets d=0 | good classes per model: R18 31, R34 43, R50 48, MNv3-S 3, MNv3-L 57, EffB0 50, Shuf 12; best epoch 79 |
| tiny | B good sets d=0.02 | good classes per model: R18 43, R34 53, R50 59, MNv3-S 7, MNv3-L 70, EffB0 64, Shuf 18; best epoch 93 |
| tiny | B good sets d=0.05 | good classes per model: R18 74, R34 79, R50 86, MNv3-S 28, MNv3-L 92, EffB0 87, Shuf 41; best epoch 84 |
| tiny | A superclass20 | K=20, cluster accuracy on calibration 49.6%; best epoch 83 |
| tiny | A kmeans-acc20 | K=20, cluster accuracy on calibration 37.1%; best epoch 115 |
| tiny | A spectral-conf10 | K=10, cluster accuracy on calibration 60.2%; best epoch 73 |

## Calibration locks and test follow-up

Status: 'routed' = a router setting won the lock; 'fallback -> X' = fixed classifier X won (the router row shown underneath as 'forced' is the cheapest routed setting inside the budget, evaluated anyway). Savings are predicted vs fixed MobileViT-S (ref) at the same B. 'shuffle' = routed - difficulty-matched shuffle control (pp, test).

| B | objective | router | family | status | cal gap / saving | test gap [95% CI] | leave MViT-S | models | test saving | shuffle added [CI] | lift vs same-share random mix | cascade @ matched share: gap / saving | pv-sub2 @ matched: gap / saving |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | energy | cascade MNv3-L->MViT-S | cascade (cascade escalate=0.05) | routed | -0.70 / +41.7% | +0.41 [-0.22, +1.04] | 94.9% | MNv3-L 95%, MViT-S 5% | +42.4% | +1.14 [+0.89, +1.39] | +0.93 | - | - |
| 1 | energy | r8w2 A kmeans-acc20 | sub (delta=0.0) | forced | -0.60 / -87.2% | -0.15 [-0.71, +0.36] | 68.9% | MNv3-L 48%, MViT-S 31%, R50 8%, R18 6%, R34 5%, EffB0 1% | -86.1% | +0.59 [+0.18, +0.98] | +0.46 | +1.21 / +5.7% | - |
| 1 | energy | r8w2 A kmeans-acc20 | sub | fallback -> MViT-S | +0.00 / +0.0% | +0.00 [+0.00, +0.00] | 0.0% | MViT-S 100% | +0.0% | - | - | - | - |
| 1 | energy | r8w2 A spectral-conf10 | sub (delta=0.015) | forced | -1.00 / -55.5% | -0.81 [-1.47, -0.15] | 94.3% | MNv3-L 56%, R18 38%, MViT-S 6% | -56.4% | +0.44 [+0.03, +0.78] | +0.42 | +0.46 / +41.9% | - |
| 1 | energy | r8w2 A spectral-conf10 | sub | fallback -> MViT-S | +0.00 / +0.0% | +0.00 [+0.00, +0.00] | 0.0% | MViT-S 100% | +0.0% | - | - | - | - |
| 1 | energy | r8w2 A superclass20 | sub (delta=0.0) | forced | -0.80 / -79.9% | -0.27 [-0.73, +0.24] | 56.6% | MViT-S 43%, MNv3-L 36%, R18 10%, R34 9%, EffB0 1% | -79.6% | +0.51 [+0.11, +0.86] | +0.34 | +0.67 / -12.0% | - |
| 1 | energy | r8w2 A superclass20 | sub | fallback -> MViT-S | +0.00 / +0.0% | +0.00 [+0.00, +0.00] | 0.0% | MViT-S 100% | +0.0% | - | - | - | - |
| 1 | energy | r8w2 B good sets d=0 | sub (t=0.44) | forced | -0.90 / -55.6% | -0.78 [-1.43, -0.14] | 86.2% | MNv3-L 38%, R18 30%, MViT-S 14%, R50 9%, R34 4%, EffB0 4%, Shuf 2% | -54.8% | +0.49 [+0.08, +0.93] | +0.47 | +1.34 / +30.4% | - |
| 1 | energy | r8w2 B good sets d=0 | sub | fallback -> MViT-S | +0.00 / +0.0% | +0.00 [+0.00, +0.00] | 0.0% | MViT-S 100% | +0.0% | - | - | - | - |
| 1 | energy | r8w2 B good sets d=0.02 | sub (t=0.75) | forced | -0.95 / -63.1% | -0.77 [-1.35, -0.24] | 74.1% | MNv3-L 33%, MViT-S 26%, R18 23%, R50 7%, R34 4%, EffB0 4%, Shuf 3% | -61.2% | +0.48 [+0.04, +0.90] | +0.31 | +1.50 / +12.8% | - |
| 1 | energy | r8w2 B good sets d=0.02 | sub | fallback -> MViT-S | +0.00 / +0.0% | +0.00 [+0.00, +0.00] | 0.0% | MViT-S 100% | +0.0% | - | - | - | - |
| 1 | energy | r8w2 B good sets d=0.05 | sub (t=0.98) | forced | -0.35 / -53.7% | -0.27 [-0.76, +0.26] | 67.2% | MViT-S 33%, R18 31%, MNv3-L 28%, R50 5%, EffB0 2% | -53.6% | +0.96 [+0.56, +1.37] | +0.75 | +1.25 / +2.8% | - |
| 1 | energy | r8w2 B good sets d=0.05 | sub | fallback -> MViT-S | +0.00 / +0.0% | +0.00 [+0.00, +0.00] | 0.0% | MViT-S 100% | +0.0% | - | - | - | - |
| 1 | energy | tiny A kmeans-acc20 | sub (delta=0.025) | forced | -0.95 / -37.8% | -1.10 [-1.85, -0.36] | 97.9% | MNv3-L 53%, R18 42%, R50 2%, MViT-S 2% | -36.3% | +0.17 [-0.21, +0.53] | +0.23 | -0.10 / +46.8% | - |
| 1 | energy | tiny A kmeans-acc20 | sub | fallback -> MViT-S | +0.00 / +0.0% | +0.00 [+0.00, +0.00] | 0.0% | MViT-S 100% | +0.0% | - | - | - | - |
| 1 | energy | tiny A spectral-conf10 | sub (delta=0.005) | forced | -0.40 / -62.1% | +0.06 [-0.43, +0.53] | 54.9% | MViT-S 45%, MNv3-L 39%, R18 16% | -61.6% | +0.81 [+0.40, +1.19] | +0.65 | +0.59 / -13.8% | - |
| 1 | energy | tiny A spectral-conf10 | sub | fallback -> MViT-S | +0.00 / +0.0% | +0.00 [+0.00, +0.00] | 0.0% | MViT-S 100% | +0.0% | - | - | - | - |
| 1 | energy | tiny A superclass20 | sub (delta=0.005) | forced | -0.80 / -63.1% | -0.33 [-0.83, +0.20] | 62.0% | MNv3-L 42%, MViT-S 38%, R18 16%, R34 3%, R50 2% | -61.4% | +0.47 [+0.09, +0.88] | +0.34 | +0.92 / -5.1% | - |
| 1 | energy | tiny A superclass20 | sub | fallback -> MViT-S | +0.00 / +0.0% | +0.00 [+0.00, +0.00] | 0.0% | MViT-S 100% | +0.0% | - | - | - | - |
| 1 | energy | tiny B good sets d=0 | sub (t=0.45) | forced | -0.95 / -47.7% | -0.63 [-1.26, -0.01] | 84.3% | MNv3-L 44%, R18 26%, MViT-S 16%, R50 6%, EffB0 4%, R34 3%, Shuf 1% | -47.9% | +0.52 [+0.09, +0.93] | +0.47 | +1.47 / +28.0% | - |
| 1 | energy | tiny B good sets d=0 | sub | fallback -> MViT-S | +0.00 / +0.0% | +0.00 [+0.00, +0.00] | 0.0% | MViT-S 100% | +0.0% | - | - | - | - |
| 1 | energy | tiny B good sets d=0.02 | sub (t=0.61) | forced | -0.90 / -50.5% | -0.74 [-1.38, -0.07] | 84.0% | MNv3-L 45%, R18 24%, MViT-S 16%, R50 6%, EffB0 4%, R34 2%, Shuf 2% | -50.3% | +0.41 [-0.01, +0.82] | +0.35 | +1.45 / +27.2% | - |
| 1 | energy | tiny B good sets d=0.02 | sub | fallback -> MViT-S | +0.00 / +0.0% | +0.00 [+0.00, +0.00] | 0.0% | MViT-S 100% | +0.0% | - | - | - | - |
| 1 | energy | tiny B good sets d=0.05 | sub (t=0.91) | forced | -0.85 / -39.7% | -0.41 [-0.96, +0.17] | 77.1% | MNv3-L 36%, R18 33%, MViT-S 23%, R50 3%, EffB0 3%, R34 1% | -39.0% | +0.76 [+0.32, +1.19] | +0.69 | +1.55 / +16.9% | - |
| 1 | energy | tiny B good sets d=0.05 | sub | fallback -> MViT-S | +0.00 / +0.0% | +0.00 [+0.00, +0.00] | 0.0% | MViT-S 100% | +0.0% | - | - | - | - |
| 1 | latency | cascade MNv3-L->MViT-S | cascade (cascade escalate=0.05) | routed | -0.70 / +18.4% | +0.41 [-0.28, +1.05] | 94.9% | MNv3-L 95%, MViT-S 5% | +19.0% | +1.14 [+0.90, +1.40] | +0.93 | - | - |
| 1 | latency | r8w2 A kmeans-acc20 | sub (delta=0.015) | routed | -1.00 / +4.9% | -0.89 [-1.51, -0.25] | 90.1% | R34 39%, R50 18%, MNv3-L 16%, R18 15%, MViT-S 10%, EffB0 2% | +4.3% | +0.40 [-0.04, +0.82] | +0.41 | +0.91 / +13.5% | - |
| 1 | latency | r8w2 A spectral-conf10 | sub (delta=0.02) | routed | -0.95 / +20.0% | -0.81 [-1.43, -0.15] | 95.8% | R18 41%, R50 27%, MNv3-L 21%, R34 7%, MViT-S 4% | +20.2% | +0.60 [+0.16, +1.04] | +0.61 | +0.27 / +20.3% | - |
| 1 | latency | r8w2 A superclass20 | sub (delta=0.005) | forced | -0.85 / -5.0% | -0.33 [-0.82, +0.19] | 69.2% | MViT-S 31%, R18 20%, R34 18%, MNv3-L 15%, R50 14%, EffB0 2% | -5.0% | +0.84 [+0.41, +1.21] | +0.67 | +1.20 / -14.4% | - |
| 1 | latency | r8w2 A superclass20 | sub | fallback -> MViT-S | +0.00 / +0.0% | +0.00 [+0.00, +0.00] | 0.0% | MViT-S 100% | +0.0% | - | - | - | - |
| 1 | latency | r8w2 B good sets d=0 | sub (t=0.49) | routed | -1.00 / +5.2% | -1.16 [-1.82, -0.56] | 82.4% | R18 27%, R34 22%, MViT-S 18%, R50 15%, MNv3-L 15%, EffB0 4% | +5.7% | +0.17 [-0.29, +0.58] | +0.12 | +1.56 / +2.7% | - |
| 1 | latency | r8w2 B good sets d=0.02 | sub (t=0.73) | routed | -0.90 / +0.4% | -0.95 [-1.51, -0.37] | 76.0% | R18 24%, MViT-S 24%, R34 19%, MNv3-L 15%, R50 14%, EffB0 4% | +0.9% | +0.36 [-0.11, +0.78] | +0.21 | +1.61 / -5.5% | - |
| 1 | latency | r8w2 B good sets d=0.05 | sub (t=0.98) | routed | -0.35 / +0.2% | -0.48 [-1.01, +0.04] | 67.2% | MViT-S 33%, R18 31%, MNv3-L 15%, R50 14%, R34 5%, EffB0 2% | +0.1% | +0.79 [+0.36, +1.19] | +0.59 | +1.25 / -17.3% | - |
| 1 | latency | tiny A kmeans-acc20 | sub (delta=0.025) | routed | -0.70 / +26.4% | -1.43 [-2.14, -0.77] | 97.9% | R18 42%, R34 27%, R50 21%, MNv3-L 8%, MViT-S 2% | +26.8% | +0.22 [-0.21, +0.61] | +0.26 | -0.10 / +23.1% | - |
| 1 | latency | tiny A spectral-conf10 | sub (delta=0.005) | forced | -0.45 / -13.4% | +0.08 [-0.41, +0.56] | 54.9% | MViT-S 45%, MNv3-L 24%, R18 16%, R34 8%, R50 7% | -12.8% | +0.93 [+0.53, +1.33] | +0.79 | +0.59 / -32.4% | - |
| 1 | latency | tiny A spectral-conf10 | sub | fallback -> MViT-S | +0.00 / +0.0% | +0.00 [+0.00, +0.00] | 0.0% | MViT-S 100% | +0.0% | - | - | - | - |
| 1 | latency | tiny A superclass20 | sub (delta=0.005) | forced | -0.35 / -9.2% | -0.30 [-0.85, +0.23] | 62.0% | MViT-S 38%, MNv3-L 18%, R50 16%, R18 16%, R34 13% | -7.9% | +0.64 [+0.20, +1.04] | +0.52 | +0.92 / -24.4% | - |
| 1 | latency | tiny A superclass20 | sub | fallback -> MViT-S | +0.00 / +0.0% | +0.00 [+0.00, +0.00] | 0.0% | MViT-S 100% | +0.0% | - | - | - | - |
| 1 | latency | tiny B good sets d=0 | sub (t=0.45) | routed | -0.75 / +8.3% | -0.83 [-1.47, -0.18] | 84.3% | R18 26%, R34 22%, MNv3-L 17%, MViT-S 16%, R50 15%, EffB0 4% | +9.0% | +0.50 [+0.06, +0.95] | +0.45 | +1.47 / +5.9% | - |
| 1 | latency | tiny B good sets d=0.02 | sub (t=0.6) | routed | -0.90 / +8.2% | -0.90 [-1.55, -0.26] | 85.4% | R18 25%, R34 21%, R50 19%, MNv3-L 17%, MViT-S 15%, EffB0 4% | +8.9% | +0.40 [-0.04, +0.85] | +0.34 | +1.45 / +6.9% | - |
| 1 | latency | tiny B good sets d=0.05 | sub (t=0.82) | routed | -0.95 / +23.0% | -1.27 [-1.95, -0.57] | 92.2% | R18 45%, R50 20%, MNv3-L 12%, R34 11%, MViT-S 8%, EffB0 4% | +24.2% | +0.28 [-0.16, +0.72] | +0.27 | +0.84 / +15.9% | - |
| 8 | energy | cascade MNv3-L->MViT-S | cascade (cascade escalate=0.05) | routed | -0.70 / +9.4% | +0.41 [-0.21, +1.03] | 94.9% | MNv3-L 95%, MViT-S 5% | +12.5% | +1.14 [+0.93, +1.37] | +0.93 | - | - |
| 8 | energy | r8w2 A kmeans-acc20 | batch (delta=0.0) | forced | -0.78 / -5.9% | -0.12 [-0.55, +0.33] | 42.8% | MViT-S 57%, MNv3-L 41%, EffB0 1% | -5.5% | +0.21 [-0.13, +0.55] | +0.12 | +0.20 / -71.5% | - |
| 8 | energy | r8w2 A kmeans-acc20 | batch | fallback -> MViT-S | +0.00 / +0.0% | +0.00 [+0.00, +0.00] | 0.0% | MViT-S 100% | +0.0% | - | - | - | - |
| 8 | energy | r8w2 A kmeans-acc20 | sub (delta=0.0) | forced | -0.70 / -208.0% | -0.13 [-0.68, +0.40] | 68.9% | MNv3-L 49%, MViT-S 31%, R34 8%, R18 6%, R50 4%, EffB0 2% | -216.9% | +0.62 [+0.22, +1.02] | +0.32 | +1.21 / -66.3% | - |
| 8 | energy | r8w2 A kmeans-acc20 | sub | fallback -> MViT-S | +0.00 / +0.0% | +0.00 [+0.00, +0.00] | 0.0% | MViT-S 100% | +0.0% | - | - | - | - |
| 8 | energy | r8w2 A spectral-conf10 | batch (delta=0.005) | routed | -0.89 / +12.9% | -0.31 [-0.86, +0.23] | 72.0% | MNv3-L 71%, MViT-S 28% | +11.4% | +0.14 [-0.18, +0.46] | +0.09 | +1.36 / -62.0% | - |
| 8 | energy | r8w2 A spectral-conf10 | sub (delta=0.015) | forced | -1.00 / -75.8% | -0.81 [-1.45, -0.23] | 94.3% | MNv3-L 56%, R18 38%, MViT-S 6% | -73.3% | +0.44 [+0.08, +0.81] | +0.38 | +0.46 / +10.5% | - |
| 8 | energy | r8w2 A spectral-conf10 | sub | fallback -> MViT-S | +0.00 / +0.0% | +0.00 [+0.00, +0.00] | 0.0% | MViT-S 100% | +0.0% | - | - | - | - |
| 8 | energy | r8w2 A superclass20 | batch (delta=0.005) | routed | -0.98 / +13.4% | -0.27 [-0.91, +0.29] | 74.9% | MNv3-L 73%, MViT-S 25%, R50 1% | +13.1% | +0.23 [-0.09, +0.58] | +0.15 | +1.51 / -58.2% | - |
| 8 | energy | r8w2 A superclass20 | sub (delta=0.0) | forced | -0.85 / -207.9% | -0.28 [-0.75, +0.20] | 56.6% | MViT-S 43%, MNv3-L 36%, R18 10%, R34 9%, EffB0 1% | -207.9% | +0.50 [+0.10, +0.86] | +0.29 | +0.67 / -70.0% | - |
| 8 | energy | r8w2 A superclass20 | sub | fallback -> MViT-S | +0.00 / +0.0% | +0.00 [+0.00, +0.00] | 0.0% | MViT-S 100% | +0.0% | - | - | - | - |
| 8 | energy | r8w2 B good sets d=0 | batch (t=0.54) | routed | -0.95 / +12.5% | -0.48 [-1.04, +0.16] | 75.5% | MNv3-L 63%, MViT-S 24%, EffB0 6%, R34 2%, R18 2%, R50 2% | +12.1% | +0.07 [-0.29, +0.41] | +0.04 | +1.52 / -56.5% | - |
| 8 | energy | r8w2 B good sets d=0 | sub (t=0.99) | forced | +0.00 / -79.2% | +0.09 [-0.01, +0.19] | 6.9% | MViT-S 93%, MNv3-L 3%, R34 2% | -86.1% | +0.25 [+0.16, +0.36] | +0.14 | +0.00 / -63.1% | - |
| 8 | energy | r8w2 B good sets d=0 | sub | fallback -> MViT-S | +0.00 / +0.0% | +0.00 [+0.00, +0.00] | 0.0% | MViT-S 100% | +0.0% | - | - | - | - |
| 8 | energy | r8w2 B good sets d=0.02 | batch (t=0.7) | routed | -0.95 / +6.0% | -0.37 [-0.89, +0.20] | 64.5% | MNv3-L 54%, MViT-S 36%, EffB0 5%, R50 2%, R34 2%, R18 1% | +5.7% | +0.11 [-0.27, +0.47] | +0.06 | +1.03 / -68.4% | - |
| 8 | energy | r8w2 B good sets d=0.02 | sub (t=0.99) | forced | -0.05 / -126.8% | -0.02 [-0.19, +0.15] | 14.8% | MViT-S 85%, MNv3-L 9%, R34 3%, EffB0 1%, R18 1%, R50 1% | -130.4% | +0.28 [+0.11, +0.47] | +0.05 | +0.01 / -66.3% | - |
| 8 | energy | r8w2 B good sets d=0.02 | sub | fallback -> MViT-S | +0.00 / +0.0% | +0.00 [+0.00, +0.00] | 0.0% | MViT-S 100% | +0.0% | - | - | - | - |
| 8 | energy | r8w2 B good sets d=0.05 | batch (t=0.92) | routed | -0.98 / +5.7% | -0.41 [-0.98, +0.08] | 65.0% | MNv3-L 52%, MViT-S 35%, EffB0 6%, R18 4%, R50 2% | +6.2% | +0.10 [-0.23, +0.49] | +0.06 | +1.06 / -68.1% | - |
| 8 | energy | r8w2 B good sets d=0.05 | sub (t=1.0) | forced | +0.00 / -29.8% | +0.00 [+0.00, +0.00] | 0.0% | MViT-S 100% | -29.5% | +0.00 [+0.00, +0.00] | -0.00 | +0.00 / -58.2% | - |
| 8 | energy | r8w2 B good sets d=0.05 | sub | fallback -> MViT-S | +0.00 / +0.0% | +0.00 [+0.00, +0.00] | 0.0% | MViT-S 100% | +0.0% | - | - | - | - |
| 8 | energy | tiny A kmeans-acc20 | batch (delta=0.0) | forced | -0.59 / -2.4% | -0.05 [-0.47, +0.36] | 36.9% | MViT-S 63%, MNv3-L 37% | +0.1% | +0.23 [-0.10, +0.56] | +0.15 | +0.10 / -70.7% | - |
| 8 | energy | tiny A kmeans-acc20 | batch | fallback -> MViT-S | +0.00 / +0.0% | +0.00 [+0.00, +0.00] | 0.0% | MViT-S 100% | +0.0% | - | - | - | - |
| 8 | energy | tiny A kmeans-acc20 | sub (delta=0.025) | forced | -1.00 / -61.2% | -1.08 [-1.77, -0.33] | 97.9% | MNv3-L 53%, R18 42%, MViT-S 2%, R50 2%, EffB0 1% | -61.1% | +0.18 [-0.14, +0.54] | +0.24 | -0.10 / +33.8% | - |
| 8 | energy | tiny A kmeans-acc20 | sub | fallback -> MViT-S | +0.00 / +0.0% | +0.00 [+0.00, +0.00] | 0.0% | MViT-S 100% | +0.0% | - | - | - | - |
| 8 | energy | tiny A spectral-conf10 | batch (delta=0.005) | routed | -0.93 / +21.6% | -0.09 [-0.64, +0.52] | 75.8% | MNv3-L 76%, MViT-S 24% | +22.3% | +0.35 [+0.05, +0.67] | +0.33 | +1.55 / -56.0% | - |
| 8 | energy | tiny A spectral-conf10 | sub (delta=0.005) | forced | -0.40 / -146.7% | +0.06 [-0.46, +0.58] | 54.9% | MViT-S 45%, MNv3-L 39%, R18 16% | -146.0% | +0.81 [+0.41, +1.21] | +0.58 | +0.59 / -70.5% | - |
| 8 | energy | tiny A spectral-conf10 | sub | fallback -> MViT-S | +0.00 / +0.0% | +0.00 [+0.00, +0.00] | 0.0% | MViT-S 100% | +0.0% | - | - | - | - |
| 8 | energy | tiny A superclass20 | batch (delta=0.005) | routed | -0.85 / +21.7% | -0.30 [-0.92, +0.31] | 76.4% | MNv3-L 76%, MViT-S 24% | +22.5% | +0.17 [-0.16, +0.47] | +0.12 | +1.56 / -55.1% | - |
| 8 | energy | tiny A superclass20 | sub (delta=0.005) | forced | -0.80 / -175.6% | -0.33 [-0.85, +0.17] | 62.0% | MNv3-L 42%, MViT-S 38%, R18 16%, R34 3%, R50 2% | -174.8% | +0.47 [+0.09, +0.84] | +0.35 | +0.92 / -68.8% | - |
| 8 | energy | tiny A superclass20 | sub | fallback -> MViT-S | +0.00 / +0.0% | +0.00 [+0.00, +0.00] | 0.0% | MViT-S 100% | +0.0% | - | - | - | - |
| 8 | energy | tiny B good sets d=0 | batch (t=0.53) | routed | -0.96 / +20.7% | -0.26 [-0.87, +0.37] | 77.9% | MNv3-L 72%, MViT-S 22%, EffB0 4%, R50 1%, R34 1% | +22.3% | +0.26 [-0.08, +0.58] | +0.21 | +1.53 / -52.9% | - |
| 8 | energy | tiny B good sets d=0 | sub (t=0.99) | forced | +0.00 / -24.7% | +0.01 [+0.00, +0.03] | 0.3% | MViT-S 100% | -23.7% | +0.02 [+0.01, +0.04] | +0.01 | +0.00 / -58.3% | - |
| 8 | energy | tiny B good sets d=0 | sub | fallback -> MViT-S | +0.00 / +0.0% | +0.00 [+0.00, +0.00] | 0.0% | MViT-S 100% | +0.0% | - | - | - | - |
| 8 | energy | tiny B good sets d=0.02 | batch (t=0.66) | routed | -1.00 / +23.1% | -0.51 [-1.13, +0.10] | 81.2% | MNv3-L 77%, MViT-S 19%, EffB0 3% | +24.5% | +0.01 [-0.30, +0.32] | -0.03 | +1.63 / -44.8% | - |
| 8 | energy | tiny B good sets d=0.02 | sub (t=0.99) | forced | +0.05 / -38.9% | +0.06 [+0.00, +0.12] | 1.9% | MViT-S 98%, MNv3-L 1% | -38.1% | +0.11 [+0.04, +0.17] | +0.05 | +0.00 / -59.8% | - |
| 8 | energy | tiny B good sets d=0.02 | sub | fallback -> MViT-S | +0.00 / +0.0% | +0.00 [+0.00, +0.00] | 0.0% | MViT-S 100% | +0.0% | - | - | - | - |
| 8 | energy | tiny B good sets d=0.05 | batch (t=0.9) | routed | -0.85 / +20.8% | -0.27 [-0.84, +0.31] | 73.1% | MNv3-L 69%, MViT-S 27%, EffB0 2%, R18 2% | +20.5% | +0.23 [-0.13, +0.58] | +0.18 | +1.43 / -60.5% | - |
| 8 | energy | tiny B good sets d=0.05 | sub (t=0.7) | forced | -1.00 / -62.1% | -1.46 [-2.17, -0.75] | 98.8% | R18 60%, MNv3-L 36%, EffB0 2%, MViT-S 1% | -63.2% | +0.19 [-0.16, +0.58] | +0.23 | -0.29 / +41.1% | - |
| 8 | energy | tiny B good sets d=0.05 | sub | fallback -> MViT-S | +0.00 / +0.0% | +0.00 [+0.00, +0.00] | 0.0% | MViT-S 100% | +0.0% | - | - | - | - |
| 8 | latency | cascade MNv3-L->MViT-S | cascade (cascade escalate=0.05) | forced | -0.70 / -27.7% | +0.41 [-0.21, +1.08] | 94.9% | MNv3-L 95%, MViT-S 5% | -23.8% | +1.14 [+0.89, +1.40] | +0.93 | - | - |
| 8 | latency | cascade MNv3-L->MViT-S | cascade | fallback -> MViT-S | +0.00 / +0.0% | +0.00 [+0.00, +0.00] | 0.0% | MViT-S 100% | -0.0% | - | - | - | - |
| 8 | latency | r8w2 A kmeans-acc20 | batch (delta=0.0) | forced | -0.77 / -24.6% | -0.18 [-0.63, +0.26] | 42.8% | MViT-S 57%, MNv3-L 38%, R50 4% | -24.3% | +0.15 [-0.19, +0.49] | +0.07 | +0.20 / -110.5% | - |
| 8 | latency | r8w2 A kmeans-acc20 | batch | fallback -> MViT-S | +0.00 / +0.0% | +0.00 [+0.00, +0.00] | 0.0% | MViT-S 100% | -0.0% | - | - | - | - |
| 8 | latency | r8w2 A kmeans-acc20 | sub (delta=0.015) | forced | -1.00 / -225.4% | -0.89 [-1.58, -0.30] | 90.1% | R34 39%, R50 18%, MNv3-L 16%, R18 15%, MViT-S 10%, EffB0 2% | -222.0% | +0.40 [-0.02, +0.85] | +0.48 | +0.91 / -52.3% | - |
| 8 | latency | r8w2 A kmeans-acc20 | sub | fallback -> MViT-S | +0.00 / +0.0% | +0.00 [+0.00, +0.00] | 0.0% | MViT-S 100% | -0.0% | - | - | - | - |
| 8 | latency | r8w2 A spectral-conf10 | batch (delta=0.005) | forced | -0.88 / -10.1% | -0.32 [-0.86, +0.23] | 72.0% | MNv3-L 54%, MViT-S 28%, R50 16%, R34 2% | -11.2% | +0.18 [-0.20, +0.54] | +0.12 | +1.36 / -106.5% | - |
| 8 | latency | r8w2 A spectral-conf10 | batch | fallback -> MViT-S | +0.00 / +0.0% | +0.00 [+0.00, +0.00] | 0.0% | MViT-S 100% | -0.0% | - | - | - | - |
| 8 | latency | r8w2 A spectral-conf10 | sub (delta=0.015) | forced | -0.95 / -161.0% | -1.06 [-1.68, -0.44] | 94.3% | MNv3-L 40%, R18 38%, R50 12%, MViT-S 6%, R34 4% | -161.8% | +0.27 [-0.13, +0.66] | +0.19 | +0.46 / -26.4% | - |
| 8 | latency | r8w2 A spectral-conf10 | sub | fallback -> MViT-S | +0.00 / +0.0% | +0.00 [+0.00, +0.00] | 0.0% | MViT-S 100% | -0.0% | - | - | - | - |
| 8 | latency | r8w2 A superclass20 | batch (delta=0.0) | forced | -0.58 / -23.8% | -0.01 [-0.44, +0.42] | 43.5% | MViT-S 56%, MNv3-L 36%, R50 6% | -23.9% | +0.29 [-0.07, +0.66] | +0.25 | +0.21 / -110.1% | - |
| 8 | latency | r8w2 A superclass20 | batch | fallback -> MViT-S | +0.00 / +0.0% | +0.00 [+0.00, +0.00] | 0.0% | MViT-S 100% | -0.0% | - | - | - | - |
| 8 | latency | r8w2 A superclass20 | sub (delta=0.0) | forced | -0.50 / -248.7% | -0.27 [-0.72, +0.20] | 56.6% | MViT-S 43%, MNv3-L 18%, R34 17%, R50 10%, R18 10%, EffB0 1% | -248.0% | +0.62 [+0.23, +0.98] | +0.48 | +0.67 / -108.6% | - |
| 8 | latency | r8w2 A superclass20 | sub | fallback -> MViT-S | +0.00 / +0.0% | +0.00 [+0.00, +0.00] | 0.0% | MViT-S 100% | -0.0% | - | - | - | - |
| 8 | latency | r8w2 B good sets d=0 | batch (t=0.56) | forced | -0.92 / -10.5% | -0.65 [-1.24, -0.05] | 69.4% | MNv3-L 35%, MViT-S 31%, R50 15%, R34 14%, EffB0 4%, R18 1% | -10.3% | +0.01 [-0.43, +0.44] | -0.03 | +1.23 / -109.4% | - |
| 8 | latency | r8w2 B good sets d=0 | batch | fallback -> MViT-S | +0.00 / +0.0% | +0.00 [+0.00, +0.00] | 0.0% | MViT-S 100% | -0.0% | - | - | - | - |
| 8 | latency | r8w2 B good sets d=0 | sub (t=0.99) | forced | +0.00 / -98.5% | +0.08 [-0.02, +0.19] | 6.9% | MViT-S 93%, R34 3%, MNv3-L 2%, R50 1% | -105.6% | +0.25 [+0.14, +0.35] | +0.11 | +0.00 / -118.7% | - |
| 8 | latency | r8w2 B good sets d=0 | sub | fallback -> MViT-S | +0.00 / +0.0% | +0.00 [+0.00, +0.00] | 0.0% | MViT-S 100% | -0.0% | - | - | - | - |
| 8 | latency | r8w2 B good sets d=0.02 | batch (t=0.71) | forced | -0.98 / -16.9% | -0.64 [-1.19, -0.10] | 60.1% | MViT-S 40%, MNv3-L 37%, R50 12%, R34 6%, EffB0 4%, R18 1% | -16.5% | -0.11 [-0.50, +0.30] | -0.18 | +0.89 / -108.9% | - |
| 8 | latency | r8w2 B good sets d=0.02 | batch | fallback -> MViT-S | +0.00 / +0.0% | +0.00 [+0.00, +0.00] | 0.0% | MViT-S 100% | -0.0% | - | - | - | - |
| 8 | latency | r8w2 B good sets d=0.02 | sub (t=0.99) | forced | -0.05 / -147.0% | -0.03 [-0.20, +0.13] | 14.8% | MViT-S 85%, MNv3-L 6%, R34 4%, R50 2%, R18 1%, EffB0 1% | -150.2% | +0.29 [+0.13, +0.45] | +0.05 | +0.01 / -123.4% | - |
| 8 | latency | r8w2 B good sets d=0.02 | sub | fallback -> MViT-S | +0.00 / +0.0% | +0.00 [+0.00, +0.00] | 0.0% | MViT-S 100% | -0.0% | - | - | - | - |
| 8 | latency | r8w2 B good sets d=0.05 | batch (t=0.93) | forced | -0.97 / -19.5% | -0.33 [-0.84, +0.19] | 58.0% | MViT-S 42%, MNv3-L 33%, R50 15%, EffB0 5%, R18 3%, R34 2% | -18.8% | +0.19 [-0.19, +0.58] | +0.12 | +0.81 / -109.1% | - |
| 8 | latency | r8w2 B good sets d=0.05 | batch | fallback -> MViT-S | +0.00 / +0.0% | +0.00 [+0.00, +0.00] | 0.0% | MViT-S 100% | -0.0% | - | - | - | - |
| 8 | latency | r8w2 B good sets d=0.05 | sub (t=1.0) | forced | +0.00 / -44.7% | +0.00 [+0.00, +0.00] | 0.0% | MViT-S 100% | -44.3% | +0.00 [+0.00, +0.00] | -0.00 | +0.00 / -99.9% | - |
| 8 | latency | r8w2 B good sets d=0.05 | sub | fallback -> MViT-S | +0.00 / +0.0% | +0.00 [+0.00, +0.00] | 0.0% | MViT-S 100% | -0.0% | - | - | - | - |
| 8 | latency | tiny A kmeans-acc20 | batch (delta=0.0) | forced | -0.59 / -25.8% | -0.06 [-0.44, +0.33] | 36.9% | MViT-S 63%, MNv3-L 36% | -23.8% | +0.22 [-0.11, +0.54] | +0.14 | +0.10 / -113.9% | - |
| 8 | latency | tiny A kmeans-acc20 | batch | fallback -> MViT-S | +0.00 / +0.0% | +0.00 [+0.00, +0.00] | 0.0% | MViT-S 100% | -0.0% | - | - | - | - |
| 8 | latency | tiny A kmeans-acc20 | sub (delta=0.025) | forced | -0.70 / -139.2% | -1.43 [-2.12, -0.73] | 97.9% | R18 42%, R34 27%, R50 21%, MNv3-L 8%, MViT-S 2% | -139.2% | +0.22 [-0.18, +0.63] | +0.22 | -0.10 / +3.8% | - |
| 8 | latency | tiny A kmeans-acc20 | sub | fallback -> MViT-S | +0.00 / +0.0% | +0.00 [+0.00, +0.00] | 0.0% | MViT-S 100% | -0.0% | - | - | - | - |
| 8 | latency | tiny A spectral-conf10 | batch (delta=0.005) | forced | -0.89 / -7.2% | -0.04 [-0.63, +0.53] | 75.8% | MNv3-L 61%, MViT-S 24%, R50 14% | -6.7% | +0.43 [+0.10, +0.81] | +0.40 | +1.55 / -101.6% | - |
| 8 | latency | tiny A spectral-conf10 | batch | fallback -> MViT-S | +0.00 / +0.0% | +0.00 [+0.00, +0.00] | 0.0% | MViT-S 100% | -0.0% | - | - | - | - |
| 8 | latency | tiny A spectral-conf10 | sub (delta=0.0) | forced | +0.00 / -211.7% | +0.25 [-0.18, +0.66] | 43.8% | MViT-S 56%, MNv3-L 21%, R18 8%, R34 8%, R50 6% | -211.1% | +0.87 [+0.49, +1.23] | +0.63 | +0.20 / -110.1% | - |
| 8 | latency | tiny A spectral-conf10 | sub | fallback -> MViT-S | +0.00 / +0.0% | +0.00 [+0.00, +0.00] | 0.0% | MViT-S 100% | -0.0% | - | - | - | - |
| 8 | latency | tiny A superclass20 | batch (delta=0.005) | forced | -0.87 / -7.5% | -0.39 [-0.97, +0.20] | 76.4% | MNv3-L 58%, MViT-S 24%, R50 17% | -6.7% | +0.11 [-0.27, +0.48] | +0.06 | +1.56 / -100.7% | - |
| 8 | latency | tiny A superclass20 | batch | fallback -> MViT-S | +0.00 / +0.0% | +0.00 [+0.00, +0.00] | 0.0% | MViT-S 100% | -0.0% | - | - | - | - |
| 8 | latency | tiny A superclass20 | sub (delta=0.0) | forced | +0.20 / -233.4% | +0.05 [-0.42, +0.50] | 49.2% | MViT-S 51%, MNv3-L 18%, R50 13%, R34 11%, R18 7% | -232.7% | +0.73 [+0.36, +1.08] | +0.64 | +0.42 / -108.3% | - |
| 8 | latency | tiny A superclass20 | sub | fallback -> MViT-S | +0.00 / +0.0% | +0.00 [+0.00, +0.00] | 0.0% | MViT-S 100% | -0.0% | - | - | - | - |
| 8 | latency | tiny B good sets d=0 | batch (t=0.53) | forced | -1.00 / -5.4% | -0.33 [-0.94, +0.26] | 77.9% | MNv3-L 46%, MViT-S 22%, R50 15%, R34 13%, EffB0 3% | -3.9% | +0.36 [-0.05, +0.78] | +0.31 | +1.53 / -98.8% | - |
| 8 | latency | tiny B good sets d=0 | batch | fallback -> MViT-S | +0.00 / +0.0% | +0.00 [+0.00, +0.00] | 0.0% | MViT-S 100% | -0.0% | - | - | - | - |
| 8 | latency | tiny B good sets d=0 | sub (t=0.99) | forced | +0.00 / -46.0% | +0.01 [+0.00, +0.03] | 0.3% | MViT-S 100% | -44.9% | +0.02 [+0.01, +0.04] | +0.01 | +0.00 / -100.3% | - |
| 8 | latency | tiny B good sets d=0 | sub | fallback -> MViT-S | +0.00 / +0.0% | +0.00 [+0.00, +0.00] | 0.0% | MViT-S 100% | -0.0% | - | - | - | - |
| 8 | latency | tiny B good sets d=0.02 | batch (t=0.68) | forced | -0.94 / -10.0% | -0.33 [-0.94, +0.22] | 71.3% | MNv3-L 51%, MViT-S 29%, R50 13%, R34 5%, EffB0 2% | -8.6% | +0.21 [-0.17, +0.57] | +0.16 | +1.29 / -108.1% | - |
| 8 | latency | tiny B good sets d=0.02 | batch | fallback -> MViT-S | +0.00 / +0.0% | +0.00 [+0.00, +0.00] | 0.0% | MViT-S 100% | -0.0% | - | - | - | - |
| 8 | latency | tiny B good sets d=0.02 | sub (t=0.99) | forced | +0.05 / -60.9% | +0.06 [+0.00, +0.12] | 1.9% | MViT-S 98%, MNv3-L 1% | -60.5% | +0.11 [+0.05, +0.17] | +0.05 | +0.00 / -106.7% | - |
| 8 | latency | tiny B good sets d=0.02 | sub | fallback -> MViT-S | +0.00 / +0.0% | +0.00 [+0.00, +0.00] | 0.0% | MViT-S 100% | -0.0% | - | - | - | - |
| 8 | latency | tiny B good sets d=0.05 | batch (t=0.9) | forced | -0.97 / -8.8% | -0.55 [-1.14, +0.05] | 73.1% | MNv3-L 46%, MViT-S 27%, R50 20%, R34 3%, EffB0 2%, R18 2% | -8.5% | +0.01 [-0.40, +0.39] | -0.04 | +1.43 / -105.2% | - |
| 8 | latency | tiny B good sets d=0.05 | batch | fallback -> MViT-S | +0.00 / +0.0% | +0.00 [+0.00, +0.00] | 0.0% | MViT-S 100% | -0.0% | - | - | - | - |
| 8 | latency | tiny B good sets d=0.05 | sub (t=0.99) | forced | -0.30 / -180.4% | -0.24 [-0.57, +0.10] | 33.6% | MViT-S 66%, MNv3-L 14%, R18 11%, R50 7%, EffB0 1% | -186.0% | +0.37 [+0.07, +0.68] | +0.16 | +0.07 / -115.1% | - |
| 8 | latency | tiny B good sets d=0.05 | sub | fallback -> MViT-S | +0.00 / +0.0% | +0.00 [+0.00, +0.00] | 0.0% | MViT-S 100% | -0.0% | - | - | - | - |
| 16 | energy | cascade MNv3-L->MViT-S | cascade (cascade escalate=0.05) | routed | -0.70 / +6.2% | +0.41 [-0.29, +1.03] | 94.9% | MNv3-L 95%, MViT-S 5% | +8.4% | +1.14 [+0.87, +1.40] | +0.93 | - | - |
| 16 | energy | r8w2 A kmeans-acc20 | batch (delta=0.0) | routed | -0.54 / +19.6% | -0.30 [-0.73, +0.07] | 34.1% | MViT-S 66%, MNv3-L 31%, EffB0 2% | +19.3% | -0.10 [-0.46, +0.24] | -0.10 | +0.09 / -15.0% | - |
| 16 | energy | r8w2 A kmeans-acc20 | sub (delta=0.0) | forced | -0.05 / -192.8% | -0.36 [-0.89, +0.13] | 68.9% | MViT-S 31%, MNv3-L 22%, R50 20%, EffB0 16%, R18 6%, R34 5% | -192.8% | +0.46 [-0.01, +0.88] | +0.38 | +1.21 / -25.3% | - |
| 16 | energy | r8w2 A kmeans-acc20 | sub | fallback -> MViT-S | +0.00 / +0.0% | +0.00 [+0.00, +0.00] | 0.0% | MViT-S 100% | +0.0% | - | - | - | - |
| 16 | energy | r8w2 A spectral-conf10 | batch (delta=0.0) | routed | -0.33 / +19.6% | -0.45 [-0.90, -0.05] | 34.2% | MViT-S 66%, MNv3-L 33% | +19.3% | -0.24 [-0.58, +0.08] | -0.26 | +0.09 / -15.0% | - |
| 16 | energy | r8w2 A spectral-conf10 | sub (delta=0.0) | forced | -0.20 / -108.3% | +0.07 [-0.34, +0.47] | 46.1% | MViT-S 54%, MNv3-L 21%, R18 13%, R50 10%, EffB0 2% | -108.8% | +0.72 [+0.38, +1.10] | +0.59 | +0.32 / -16.5% | - |
| 16 | energy | r8w2 A spectral-conf10 | sub | fallback -> MViT-S | +0.00 / +0.0% | +0.00 [+0.00, +0.00] | 0.0% | MViT-S 100% | +0.0% | - | - | - | - |
| 16 | energy | r8w2 A superclass20 | batch (delta=0.0) | routed | -0.48 / +21.2% | -0.32 [-0.68, +0.10] | 36.0% | MViT-S 64%, MNv3-L 34%, EffB0 2% | +20.1% | -0.09 [-0.44, +0.22] | -0.11 | +0.10 / -15.0% | - |
| 16 | energy | r8w2 A superclass20 | sub (delta=0.02) | forced | -1.00 / -119.6% | -0.96 [-1.65, -0.22] | 95.9% | R18 38%, R50 33%, EffB0 17%, MNv3-L 8%, MViT-S 4% | -121.0% | +0.42 [-0.07, +0.89] | +0.38 | +0.26 / +15.0% | - |
| 16 | energy | r8w2 A superclass20 | sub | fallback -> MViT-S | +0.00 / +0.0% | +0.00 [+0.00, +0.00] | 0.0% | MViT-S 100% | +0.0% | - | - | - | - |
| 16 | energy | r8w2 B good sets d=0 | batch (t=0.57) | routed | -0.89 / +26.3% | -0.45 [-0.99, +0.13] | 61.0% | MViT-S 39%, MNv3-L 35%, R50 12%, EffB0 12%, R34 2% | +25.9% | +0.03 [-0.39, +0.42] | -0.02 | +0.93 / -23.4% | - |
| 16 | energy | r8w2 B good sets d=0 | sub (t=0.99) | forced | +0.00 / -41.9% | +0.06 [-0.04, +0.17] | 6.9% | MViT-S 93%, R34 3%, R50 2%, MNv3-L 2%, EffB0 1% | -46.5% | +0.22 [+0.12, +0.32] | +0.12 | +0.00 / -31.5% | - |
| 16 | energy | r8w2 B good sets d=0 | sub | fallback -> MViT-S | +0.00 / +0.0% | +0.00 [+0.00, +0.00] | 0.0% | MViT-S 100% | +0.0% | - | - | - | - |
| 16 | energy | r8w2 B good sets d=0.02 | batch (t=0.69) | routed | -0.99 / +30.5% | -0.20 [-0.70, +0.34] | 68.6% | MNv3-L 41%, MViT-S 31%, EffB0 16%, R50 11% | +29.8% | +0.31 [-0.11, +0.70] | +0.28 | +1.23 / -25.7% | - |
| 16 | energy | r8w2 B good sets d=0.02 | sub (t=0.99) | forced | -0.10 / -85.6% | -0.06 [-0.23, +0.10] | 14.8% | MViT-S 85%, MNv3-L 5%, R34 3%, R50 3%, EffB0 2%, R18 1% | -85.6% | +0.26 [+0.10, +0.41] | +0.11 | +0.01 / -24.0% | - |
| 16 | energy | r8w2 B good sets d=0.02 | sub | fallback -> MViT-S | +0.00 / +0.0% | +0.00 [+0.00, +0.00] | 0.0% | MViT-S 100% | +0.0% | - | - | - | - |
| 16 | energy | r8w2 B good sets d=0.05 | batch (t=0.91) | routed | -0.88 / +27.2% | -0.39 [-0.98, +0.19] | 69.3% | MNv3-L 41%, MViT-S 31%, R50 16%, EffB0 12% | +28.6% | +0.08 [-0.34, +0.49] | +0.08 | +1.20 / -25.5% | - |
| 16 | energy | r8w2 B good sets d=0.05 | sub (t=1.0) | routed | +0.00 / +3.9% | +0.00 [+0.00, +0.00] | 0.0% | MViT-S 100% | +4.3% | +0.00 [+0.00, +0.00] | +0.00 | +0.00 / -37.5% | - |
| 16 | energy | tiny A kmeans-acc20 | batch (delta=0.0) | routed | -0.37 / +19.7% | -0.24 [-0.60, +0.11] | 26.4% | MViT-S 74%, MNv3-L 26% | +20.8% | -0.05 [-0.36, +0.25] | -0.09 | +0.08 / -17.0% | - |
| 16 | energy | tiny A kmeans-acc20 | sub (delta=0.0) | forced | -0.20 / -153.0% | -0.26 [-0.79, +0.25] | 57.9% | MViT-S 42%, MNv3-L 25%, R50 16%, EffB0 14%, R18 2% | -151.8% | +0.35 [-0.06, +0.72] | +0.22 | +0.81 / -22.0% | - |
| 16 | energy | tiny A kmeans-acc20 | sub | fallback -> MViT-S | +0.00 / +0.0% | +0.00 [+0.00, +0.00] | 0.0% | MViT-S 100% | +0.0% | - | - | - | - |
| 16 | energy | tiny A spectral-conf10 | batch (delta=0.0) | routed | -0.39 / +21.8% | -0.55 [-0.97, -0.19] | 29.4% | MViT-S 71%, MNv3-L 29% | +22.0% | -0.37 [-0.68, -0.05] | -0.39 | +0.08 / -16.0% | - |
| 16 | energy | tiny A spectral-conf10 | sub (delta=0.0) | forced | -0.25 / -116.3% | +0.19 [-0.24, +0.60] | 43.8% | MViT-S 56%, MNv3-L 19%, R50 13%, R18 8%, EffB0 3% | -114.2% | +0.75 [+0.37, +1.15] | +0.60 | +0.20 / -15.5% | - |
| 16 | energy | tiny A spectral-conf10 | sub | fallback -> MViT-S | +0.00 / +0.0% | +0.00 [+0.00, +0.00] | 0.0% | MViT-S 100% | +0.0% | - | - | - | - |
| 16 | energy | tiny A superclass20 | batch (delta=0.0) | routed | -0.37 / +21.5% | -0.48 [-0.82, -0.13] | 30.7% | MViT-S 69%, MNv3-L 30% | +22.6% | -0.29 [-0.61, +0.01] | -0.31 | +0.08 / -15.4% | - |
| 16 | energy | tiny A superclass20 | sub (delta=0.0) | forced | +0.10 / -149.7% | -0.08 [-0.56, +0.36] | 49.2% | MViT-S 51%, R50 19%, MNv3-L 15%, R18 7%, EffB0 6%, R34 2% | -147.9% | +0.55 [+0.13, +0.96] | +0.41 | +0.42 / -18.0% | - |
| 16 | energy | tiny A superclass20 | sub | fallback -> MViT-S | +0.00 / +0.0% | +0.00 [+0.00, +0.00] | 0.0% | MViT-S 100% | +0.0% | - | - | - | - |
| 16 | energy | tiny B good sets d=0 | batch (t=0.56) | routed | -0.92 / +33.0% | -0.49 [-1.07, +0.06] | 62.1% | MNv3-L 44%, MViT-S 38%, EffB0 13%, R50 5% | +34.2% | -0.04 [-0.46, +0.33] | -0.08 | +0.92 / -24.1% | - |
| 16 | energy | tiny B good sets d=0 | sub (t=0.99) | routed | +0.00 / +5.2% | +0.01 [+0.00, +0.03] | 0.3% | MViT-S 100% | +6.2% | +0.02 [+0.01, +0.04] | +0.01 | +0.00 / -37.4% | - |
| 16 | energy | tiny B good sets d=0.02 | batch (t=0.69) | routed | -0.90 / +35.5% | -0.80 [-1.38, -0.19] | 67.5% | MNv3-L 48%, MViT-S 32%, EffB0 16%, R50 3% | +37.4% | -0.30 [-0.72, +0.08] | -0.34 | +1.26 / -25.9% | - |
| 16 | energy | tiny B good sets d=0.02 | sub (t=0.99) | forced | +0.05 / -9.2% | +0.06 [+0.00, +0.13] | 1.9% | MViT-S 98%, MNv3-L 1% | -8.7% | +0.10 [+0.04, +0.17] | +0.06 | +0.00 / -36.0% | - |
| 16 | energy | tiny B good sets d=0.02 | sub | fallback -> MViT-S | +0.00 / +0.0% | +0.00 [+0.00, +0.00] | 0.0% | MViT-S 100% | +0.0% | - | - | - | - |
| 16 | energy | tiny B good sets d=0.05 | batch (t=0.91) | routed | -0.88 / +34.8% | -0.49 [-1.08, +0.10] | 61.9% | MNv3-L 49%, MViT-S 38%, R50 7%, EffB0 6% | +33.8% | -0.07 [-0.46, +0.32] | -0.11 | +0.93 / -24.0% | - |
| 16 | energy | tiny B good sets d=0.05 | sub (t=0.99) | forced | -0.35 / -109.9% | -0.24 [-0.56, +0.11] | 33.6% | MViT-S 66%, R18 11%, MNv3-L 9%, R50 7%, EffB0 6% | -112.5% | +0.39 [+0.09, +0.70] | +0.28 | +0.07 / -15.0% | - |
| 16 | energy | tiny B good sets d=0.05 | sub | fallback -> MViT-S | +0.00 / +0.0% | +0.00 [+0.00, +0.00] | 0.0% | MViT-S 100% | +0.0% | - | - | - | - |
| 16 | latency | cascade MNv3-L->MViT-S | cascade (cascade escalate=0.05) | forced | -0.70 / -55.2% | +0.41 [-0.26, +1.12] | 94.9% | MNv3-L 95%, MViT-S 5% | -51.2% | +1.14 [+0.88, +1.42] | +0.93 | - | - |
| 16 | latency | cascade MNv3-L->MViT-S | cascade | fallback -> MViT-S | +0.00 / +0.0% | +0.00 [+0.00, +0.00] | 0.0% | MViT-S 100% | +0.0% | - | - | - | - |
| 16 | latency | r8w2 A kmeans-acc20 | batch (delta=0.0) | forced | -0.54 / -30.7% | -0.30 [-0.71, +0.13] | 34.1% | MViT-S 66%, MNv3-L 31%, EffB0 2% | -30.9% | -0.10 [-0.44, +0.23] | -0.10 | +0.09 / -85.6% | - |
| 16 | latency | r8w2 A kmeans-acc20 | batch | fallback -> MViT-S | +0.00 / +0.0% | +0.00 [+0.00, +0.00] | 0.0% | MViT-S 100% | +0.0% | - | - | - | - |
| 16 | latency | r8w2 A kmeans-acc20 | sub (delta=0.0) | forced | -0.20 / -357.4% | -0.35 [-0.86, +0.20] | 68.9% | MViT-S 31%, MNv3-L 22%, R50 17%, EffB0 16%, R34 9%, R18 6% | -358.5% | +0.49 [+0.07, +0.90] | +0.40 | +1.21 / -102.8% | - |
| 16 | latency | r8w2 A kmeans-acc20 | sub | fallback -> MViT-S | +0.00 / +0.0% | +0.00 [+0.00, +0.00] | 0.0% | MViT-S 100% | +0.0% | - | - | - | - |
| 16 | latency | r8w2 A spectral-conf10 | batch (delta=0.0) | forced | -0.33 / -30.4% | -0.45 [-0.87, -0.01] | 34.2% | MViT-S 66%, MNv3-L 33% | -30.7% | -0.24 [-0.57, +0.09] | -0.26 | +0.09 / -85.7% | - |
| 16 | latency | r8w2 A spectral-conf10 | batch | fallback -> MViT-S | +0.00 / +0.0% | +0.00 [+0.00, +0.00] | 0.0% | MViT-S 100% | +0.0% | - | - | - | - |
| 16 | latency | r8w2 A spectral-conf10 | sub (delta=0.0) | forced | -0.05 / -231.1% | +0.20 [-0.22, +0.62] | 46.1% | MViT-S 54%, MNv3-L 21%, R18 13%, R34 8%, R50 3%, EffB0 1% | -234.1% | +0.93 [+0.59, +1.31] | +0.79 | +0.32 / -94.8% | - |
| 16 | latency | r8w2 A spectral-conf10 | sub | fallback -> MViT-S | +0.00 / +0.0% | +0.00 [+0.00, +0.00] | 0.0% | MViT-S 100% | +0.0% | - | - | - | - |
| 16 | latency | r8w2 A superclass20 | batch (delta=0.0) | forced | -0.48 / -28.7% | -0.32 [-0.74, +0.07] | 36.0% | MViT-S 64%, MNv3-L 34%, EffB0 2% | -30.0% | -0.09 [-0.42, +0.25] | -0.11 | +0.10 / -86.0% | - |
| 16 | latency | r8w2 A superclass20 | batch | fallback -> MViT-S | +0.00 / +0.0% | +0.00 [+0.00, +0.00] | 0.0% | MViT-S 100% | +0.0% | - | - | - | - |
| 16 | latency | r8w2 A superclass20 | sub (delta=0.0) | forced | -0.75 / -313.7% | -0.18 [-0.66, +0.33] | 56.6% | MViT-S 43%, R34 17%, MNv3-L 15%, R50 10%, R18 10%, EffB0 5% | -312.8% | +0.72 [+0.29, +1.13] | +0.52 | +0.67 / -103.4% | - |
| 16 | latency | r8w2 A superclass20 | sub | fallback -> MViT-S | +0.00 / +0.0% | +0.00 [+0.00, +0.00] | 0.0% | MViT-S 100% | +0.0% | - | - | - | - |
| 16 | latency | r8w2 B good sets d=0 | batch (t=0.57) | forced | -0.92 / -18.6% | -0.48 [-1.00, +0.05] | 61.0% | MViT-S 39%, MNv3-L 35%, EffB0 11%, R50 10%, R34 5% | -18.4% | +0.03 [-0.40, +0.46] | -0.01 | +0.93 / -104.3% | - |
| 16 | latency | r8w2 B good sets d=0 | batch | fallback -> MViT-S | +0.00 / +0.0% | +0.00 [+0.00, +0.00] | 0.0% | MViT-S 100% | +0.0% | - | - | - | - |
| 16 | latency | r8w2 B good sets d=0 | sub (t=0.99) | forced | +0.00 / -105.8% | +0.07 [-0.03, +0.17] | 6.9% | MViT-S 93%, R34 3%, MNv3-L 2%, R50 1%, EffB0 1% | -112.9% | +0.24 [+0.13, +0.35] | +0.14 | +0.00 / -94.5% | - |
| 16 | latency | r8w2 B good sets d=0 | sub | fallback -> MViT-S | +0.00 / +0.0% | +0.00 [+0.00, +0.00] | 0.0% | MViT-S 100% | +0.0% | - | - | - | - |
| 16 | latency | r8w2 B good sets d=0.02 | batch (t=0.69) | forced | -0.97 / -16.4% | -0.18 [-0.70, +0.37] | 68.6% | MNv3-L 41%, MViT-S 31%, EffB0 16%, R50 10%, R34 2% | -16.6% | +0.35 [-0.05, +0.77] | +0.32 | +1.23 / -103.1% | - |
| 16 | latency | r8w2 B good sets d=0.02 | batch | fallback -> MViT-S | +0.00 / +0.0% | +0.00 [+0.00, +0.00] | 0.0% | MViT-S 100% | +0.0% | - | - | - | - |
| 16 | latency | r8w2 B good sets d=0.02 | sub (t=0.99) | forced | -0.05 / -166.7% | -0.06 [-0.22, +0.12] | 14.8% | MViT-S 85%, MNv3-L 5%, R34 4%, R50 2%, EffB0 2%, R18 1% | -169.2% | +0.26 [+0.12, +0.43] | +0.11 | +0.01 / -90.2% | - |
| 16 | latency | r8w2 B good sets d=0.02 | sub | fallback -> MViT-S | +0.00 / +0.0% | +0.00 [+0.00, +0.00] | 0.0% | MViT-S 100% | +0.0% | - | - | - | - |
| 16 | latency | r8w2 B good sets d=0.05 | batch (t=0.91) | forced | -0.86 / -17.7% | -0.35 [-0.97, +0.27] | 69.3% | MNv3-L 41%, MViT-S 31%, R50 15%, EffB0 12% | -16.5% | +0.13 [-0.25, +0.52] | +0.13 | +1.20 / -102.6% | - |
| 16 | latency | r8w2 B good sets d=0.05 | batch | fallback -> MViT-S | +0.00 / +0.0% | +0.00 [+0.00, +0.00] | 0.0% | MViT-S 100% | +0.0% | - | - | - | - |
| 16 | latency | r8w2 B good sets d=0.05 | sub (t=1.0) | forced | +0.00 / -46.0% | +0.00 [+0.00, +0.00] | 0.0% | MViT-S 100% | -45.6% | +0.00 [+0.00, +0.00] | +0.00 | +0.00 / -101.5% | - |
| 16 | latency | r8w2 B good sets d=0.05 | sub | fallback -> MViT-S | +0.00 / +0.0% | +0.00 [+0.00, +0.00] | 0.0% | MViT-S 100% | +0.0% | - | - | - | - |
| 16 | latency | tiny A kmeans-acc20 | batch (delta=0.0) | forced | -0.37 / -29.2% | -0.24 [-0.57, +0.11] | 26.4% | MViT-S 74%, MNv3-L 26% | -28.1% | -0.05 [-0.37, +0.27] | -0.09 | +0.08 / -84.7% | - |
| 16 | latency | tiny A kmeans-acc20 | batch | fallback -> MViT-S | +0.00 / +0.0% | +0.00 [+0.00, +0.00] | 0.0% | MViT-S 100% | +0.0% | - | - | - | - |
| 16 | latency | tiny A kmeans-acc20 | sub (delta=0.025) | forced | -0.95 / -185.3% | -1.48 [-2.13, -0.83] | 97.9% | R18 42%, R34 27%, R50 21%, MNv3-L 5%, EffB0 3%, MViT-S 2% | -187.8% | +0.18 [-0.23, +0.58] | +0.20 | -0.10 / -10.9% | - |
| 16 | latency | tiny A kmeans-acc20 | sub | fallback -> MViT-S | +0.00 / +0.0% | +0.00 [+0.00, +0.00] | 0.0% | MViT-S 100% | +0.0% | - | - | - | - |
| 16 | latency | tiny A spectral-conf10 | batch (delta=0.0) | forced | -0.39 / -27.1% | -0.55 [-0.92, -0.17] | 29.4% | MViT-S 71%, MNv3-L 29% | -26.8% | -0.37 [-0.70, -0.01] | -0.39 | +0.08 / -84.6% | - |
| 16 | latency | tiny A spectral-conf10 | batch | fallback -> MViT-S | +0.00 / +0.0% | +0.00 [+0.00, +0.00] | 0.0% | MViT-S 100% | +0.0% | - | - | - | - |
| 16 | latency | tiny A spectral-conf10 | sub (delta=0.0) | forced | +0.00 / -252.2% | +0.26 [-0.18, +0.69] | 43.8% | MViT-S 56%, MNv3-L 19%, R18 8%, R34 8%, R50 6%, EffB0 2% | -254.9% | +0.89 [+0.50, +1.28] | +0.76 | +0.20 / -92.3% | - |
| 16 | latency | tiny A spectral-conf10 | sub | fallback -> MViT-S | +0.00 / +0.0% | +0.00 [+0.00, +0.00] | 0.0% | MViT-S 100% | +0.0% | - | - | - | - |
| 16 | latency | tiny A superclass20 | batch (delta=0.0) | forced | -0.37 / -27.2% | -0.48 [-0.83, -0.12] | 30.7% | MViT-S 69%, MNv3-L 30% | -26.2% | -0.29 [-0.61, +0.04] | -0.31 | +0.08 / -84.2% | - |
| 16 | latency | tiny A superclass20 | batch | fallback -> MViT-S | +0.00 / +0.0% | +0.00 [+0.00, +0.00] | 0.0% | MViT-S 100% | +0.0% | - | - | - | - |
| 16 | latency | tiny A superclass20 | sub (delta=0.02) | forced | -1.00 / -255.2% | -1.10 [-1.88, -0.31] | 97.2% | R18 35%, R50 27%, R34 17%, EffB0 13%, MNv3-L 5%, MViT-S 3% | -257.5% | +0.37 [-0.11, +0.82] | +0.43 | +0.16 / -25.4% | - |
| 16 | latency | tiny A superclass20 | sub | fallback -> MViT-S | +0.00 / +0.0% | +0.00 [+0.00, +0.00] | 0.0% | MViT-S 100% | +0.0% | - | - | - | - |
| 16 | latency | tiny B good sets d=0 | batch (t=0.56) | forced | -0.93 / -14.0% | -0.49 [-1.04, +0.04] | 62.1% | MNv3-L 44%, MViT-S 38%, EffB0 13%, R50 4% | -13.5% | -0.04 [-0.44, +0.36] | -0.07 | +0.92 / -104.4% | - |
| 16 | latency | tiny B good sets d=0 | batch | fallback -> MViT-S | +0.00 / +0.0% | +0.00 [+0.00, +0.00] | 0.0% | MViT-S 100% | +0.0% | - | - | - | - |
| 16 | latency | tiny B good sets d=0 | sub (t=0.99) | forced | +0.00 / -44.2% | +0.01 [+0.00, +0.03] | 0.3% | MViT-S 100% | -42.8% | +0.02 [+0.01, +0.04] | +0.01 | +0.00 / -101.3% | - |
| 16 | latency | tiny B good sets d=0 | sub | fallback -> MViT-S | +0.00 / +0.0% | +0.00 [+0.00, +0.00] | 0.0% | MViT-S 100% | +0.0% | - | - | - | - |
| 16 | latency | tiny B good sets d=0.02 | batch (t=0.69) | forced | -0.89 / -12.9% | -0.80 [-1.38, -0.25] | 67.5% | MNv3-L 48%, MViT-S 32%, EffB0 16%, R50 3% | -11.7% | -0.30 [-0.67, +0.11] | -0.34 | +1.26 / -103.4% | - |
| 16 | latency | tiny B good sets d=0.02 | batch | fallback -> MViT-S | +0.00 / +0.0% | +0.00 [+0.00, +0.00] | 0.0% | MViT-S 100% | +0.0% | - | - | - | - |
| 16 | latency | tiny B good sets d=0.02 | sub (t=0.99) | forced | +0.05 / -60.4% | +0.06 [+0.00, +0.12] | 1.9% | MViT-S 98%, MNv3-L 1% | -60.1% | +0.11 [+0.05, +0.17] | +0.06 | +0.00 / -98.0% | - |
| 16 | latency | tiny B good sets d=0.02 | sub | fallback -> MViT-S | +0.00 / +0.0% | +0.00 [+0.00, +0.00] | 0.0% | MViT-S 100% | +0.0% | - | - | - | - |
| 16 | latency | tiny B good sets d=0.05 | batch (t=0.91) | forced | -0.87 / -12.5% | -0.49 [-1.08, +0.07] | 61.9% | MNv3-L 49%, MViT-S 38%, R50 7%, EffB0 6% | -13.4% | -0.07 [-0.45, +0.30] | -0.11 | +0.93 / -104.4% | - |
| 16 | latency | tiny B good sets d=0.05 | batch | fallback -> MViT-S | +0.00 / +0.0% | +0.00 [+0.00, +0.00] | 0.0% | MViT-S 100% | +0.0% | - | - | - | - |
| 16 | latency | tiny B good sets d=0.05 | sub (t=0.99) | forced | -0.35 / -224.9% | -0.24 [-0.57, +0.10] | 33.6% | MViT-S 66%, R18 11%, MNv3-L 9%, R50 7%, EffB0 6% | -230.2% | +0.39 [+0.08, +0.71] | +0.28 | +0.07 / -85.2% | - |
| 16 | latency | tiny B good sets d=0.05 | sub | fallback -> MViT-S | +0.00 / +0.0% | +0.00 [+0.00, +0.00] | 0.0% | MViT-S 100% | +0.0% | - | - | - | - |
| 32 | energy | cascade MNv3-L->MViT-S | cascade (cascade escalate=0.05) | forced | -0.68 / -35.1% | +0.40 [-0.30, +1.10] | 94.9% | MNv3-L 95%, MViT-S 5% | -35.4% | +1.14 [+0.89, +1.37] | +0.92 | - | - |
| 32 | energy | cascade MNv3-L->MViT-S | cascade | fallback -> MViT-S | +0.00 / +0.0% | +0.00 [+0.00, +0.00] | 0.0% | MViT-S 100% | -0.0% | - | - | - | - |
| 32 | energy | r8w2 A kmeans-acc20 | batch (delta=0.0) | routed | -0.49 / +5.5% | -0.29 [-0.67, +0.07] | 28.2% | MViT-S 72%, MNv3-L 28% | +5.7% | -0.11 [-0.43, +0.20] | -0.14 | +0.08 / -59.0% | - |
| 32 | energy | r8w2 A kmeans-acc20 | sub (delta=0.005) | forced | -0.98 / -170.3% | -0.42 [-1.04, +0.21] | 80.5% | MNv3-L 44%, R34 23%, MViT-S 19%, R18 8%, R50 3%, EffB0 2% | -166.3% | +0.58 [+0.19, +0.96] | +0.49 | +1.61 / -46.4% | - |
| 32 | energy | r8w2 A kmeans-acc20 | sub | fallback -> MViT-S | +0.00 / +0.0% | +0.00 [+0.00, +0.00] | 0.0% | MViT-S 100% | -0.0% | - | - | - | - |
| 32 | energy | r8w2 A spectral-conf10 | batch (delta=0.0) | routed | -0.40 / +6.5% | -0.48 [-0.87, -0.11] | 28.8% | MViT-S 71%, MNv3-L 29% | +6.0% | -0.29 [-0.63, +0.02] | -0.32 | +0.08 / -58.7% | - |
| 32 | energy | r8w2 A spectral-conf10 | sub (delta=0.03) | forced | -0.79 / -80.8% | -0.79 [-1.51, -0.06] | 100.0% | R18 45%, R34 26%, MNv3-L 24%, R50 5% | -82.0% | +0.89 [+0.49, +1.28] | +0.89 | -0.55 / +36.3% | - |
| 32 | energy | r8w2 A spectral-conf10 | sub | fallback -> MViT-S | +0.00 / +0.0% | +0.00 [+0.00, +0.00] | 0.0% | MViT-S 100% | -0.0% | - | - | - | - |
| 32 | energy | r8w2 A superclass20 | batch (delta=0.0) | routed | -0.37 / +8.2% | -0.41 [-0.77, -0.03] | 31.7% | MViT-S 68%, MNv3-L 32% | +7.5% | -0.21 [-0.51, +0.10] | -0.24 | +0.07 / -59.4% | - |
| 32 | energy | r8w2 A superclass20 | sub (delta=0.0) | forced | -0.85 / -139.5% | -0.36 [-0.82, +0.06] | 56.6% | MViT-S 43%, MNv3-L 28%, R34 17%, R18 10%, EffB0 1% | -142.0% | +0.51 [+0.08, +0.91] | +0.42 | +0.67 / -51.4% | - |
| 32 | energy | r8w2 A superclass20 | sub | fallback -> MViT-S | +0.00 / +0.0% | +0.00 [+0.00, +0.00] | 0.0% | MViT-S 100% | -0.0% | - | - | - | - |
| 32 | energy | r8w2 B good sets d=0 | batch (t=0.57) | routed | -0.87 / +21.6% | -0.41 [-0.93, +0.13] | 56.7% | MNv3-L 54%, MViT-S 43%, EffB0 2% | +19.4% | -0.10 [-0.44, +0.28] | -0.08 | +0.70 / -51.3% | - |
| 32 | energy | r8w2 B good sets d=0 | sub (t=0.99) | forced | +0.00 / -101.9% | +0.08 [-0.02, +0.19] | 6.9% | MViT-S 93%, R34 3%, MNv3-L 2% | -114.7% | +0.25 [+0.15, +0.35] | +0.20 | +0.00 / -55.5% | - |
| 32 | energy | r8w2 B good sets d=0 | sub | fallback -> MViT-S | +0.00 / +0.0% | +0.00 [+0.00, +0.00] | 0.0% | MViT-S 100% | -0.0% | - | - | - | - |
| 32 | energy | r8w2 B good sets d=0.02 | batch (t=0.69) | routed | -0.97 / +26.5% | -0.54 [-1.15, +0.05] | 71.8% | MNv3-L 68%, MViT-S 28%, EffB0 3% | +26.9% | -0.11 [-0.42, +0.21] | -0.13 | +1.35 / -39.6% | - |
| 32 | energy | r8w2 B good sets d=0.02 | sub (t=0.99) | forced | +0.00 / -159.0% | -0.03 [-0.18, +0.14] | 14.8% | MViT-S 85%, MNv3-L 7%, R34 4%, EffB0 1%, R18 1%, R50 1% | -162.9% | +0.29 [+0.13, +0.46] | +0.19 | +0.01 / -61.5% | - |
| 32 | energy | r8w2 B good sets d=0.02 | sub | fallback -> MViT-S | +0.00 / +0.0% | +0.00 [+0.00, +0.00] | 0.0% | MViT-S 100% | -0.0% | - | - | - | - |
| 32 | energy | r8w2 B good sets d=0.05 | batch (t=0.91) | routed | -0.92 / +24.1% | -0.55 [-1.10, -0.03] | 67.3% | MNv3-L 65%, MViT-S 33%, EffB0 2% | +25.0% | -0.21 [-0.57, +0.16] | -0.17 | +1.23 / -39.9% | - |
| 32 | energy | r8w2 B good sets d=0.05 | sub (t=1.0) | forced | +0.00 / -9.9% | +0.00 [+0.00, +0.00] | 0.0% | MViT-S 100% | -8.9% | +0.00 [+0.00, +0.00] | -0.00 | +0.00 / -60.7% | - |
| 32 | energy | r8w2 B good sets d=0.05 | sub | fallback -> MViT-S | +0.00 / +0.0% | +0.00 [+0.00, +0.00] | 0.0% | MViT-S 100% | -0.0% | - | - | - | - |
| 32 | energy | tiny A kmeans-acc20 | batch (delta=0.0) | routed | -0.27 / +5.2% | -0.20 [-0.49, +0.07] | 22.4% | MViT-S 78%, MNv3-L 22% | +8.6% | -0.06 [-0.33, +0.21] | -0.08 | +0.04 / -61.7% | - |
| 32 | energy | tiny A kmeans-acc20 | sub (delta=0.025) | forced | -0.29 / -111.0% | -1.24 [-1.97, -0.54] | 97.9% | R18 42%, R34 27%, MNv3-L 26%, MViT-S 2%, R50 2%, EffB0 1% | -107.8% | +0.38 [-0.02, +0.76] | +0.38 | -0.11 / -2.8% | - |
| 32 | energy | tiny A kmeans-acc20 | sub | fallback -> MViT-S | +0.00 / +0.0% | +0.00 [+0.00, +0.00] | 0.0% | MViT-S 100% | -0.0% | - | - | - | - |
| 32 | energy | tiny A spectral-conf10 | batch (delta=0.0) | routed | -0.37 / +8.2% | -0.39 [-0.73, -0.06] | 23.1% | MViT-S 77%, MNv3-L 23% | +8.9% | -0.26 [-0.57, +0.05] | -0.26 | +0.03 / -61.6% | - |
| 32 | energy | tiny A spectral-conf10 | sub (delta=0.005) | forced | -0.30 / -109.9% | +0.13 [-0.37, +0.65] | 54.9% | MViT-S 45%, MNv3-L 31%, R18 16%, R34 8% | -110.2% | +0.97 [+0.55, +1.37] | +0.87 | +0.59 / -53.6% | - |
| 32 | energy | tiny A spectral-conf10 | sub | fallback -> MViT-S | +0.00 / +0.0% | +0.00 [+0.00, +0.00] | 0.0% | MViT-S 100% | -0.0% | - | - | - | - |
| 32 | energy | tiny A superclass20 | batch (delta=0.0) | routed | -0.31 / +8.1% | -0.38 [-0.72, -0.04] | 26.9% | MViT-S 73%, MNv3-L 27% | +10.9% | -0.22 [-0.53, +0.08] | -0.23 | +0.08 / -59.6% | - |
| 32 | energy | tiny A superclass20 | sub (delta=0.02) | forced | -0.80 / -121.2% | -0.68 [-1.38, +0.02] | 97.2% | MNv3-L 42%, R18 35%, R34 17%, R50 4%, MViT-S 3% | -120.6% | +0.69 [+0.30, +1.11] | +0.70 | +0.15 / -15.3% | - |
| 32 | energy | tiny A superclass20 | sub | fallback -> MViT-S | +0.00 / +0.0% | +0.00 [+0.00, +0.00] | 0.0% | MViT-S 100% | -0.0% | - | - | - | - |
| 32 | energy | tiny B good sets d=0 | batch (t=0.55) | routed | -0.99 / +33.2% | -0.53 [-1.13, +0.09] | 76.0% | MNv3-L 75%, MViT-S 24% | +36.0% | -0.14 [-0.44, +0.18] | -0.11 | +1.57 / -43.1% | - |
| 32 | energy | tiny B good sets d=0 | sub (t=0.99) | forced | +0.00 / -12.2% | +0.01 [+0.00, +0.03] | 0.3% | MViT-S 100% | -9.9% | +0.02 [+0.01, +0.04] | +0.01 | +0.00 / -60.6% | - |
| 32 | energy | tiny B good sets d=0 | sub | fallback -> MViT-S | +0.00 / +0.0% | +0.00 [+0.00, +0.00] | 0.0% | MViT-S 100% | -0.0% | - | - | - | - |
| 32 | energy | tiny B good sets d=0.02 | batch (t=0.69) | routed | -0.92 / +30.7% | -0.36 [-1.04, +0.25] | 74.7% | MNv3-L 73%, MViT-S 25%, EffB0 1% | +35.1% | +0.03 [-0.28, +0.36] | +0.06 | +1.50 / -40.4% | - |
| 32 | energy | tiny B good sets d=0.02 | sub (t=0.99) | forced | +0.05 / -41.3% | +0.06 [+0.00, +0.12] | 1.9% | MViT-S 98%, MNv3-L 1% | -42.4% | +0.11 [+0.05, +0.17] | +0.08 | +0.00 / -58.0% | - |
| 32 | energy | tiny B good sets d=0.02 | sub | fallback -> MViT-S | +0.00 / +0.0% | +0.00 [+0.00, +0.00] | 0.0% | MViT-S 100% | -0.0% | - | - | - | - |
| 32 | energy | tiny B good sets d=0.05 | batch (t=0.91) | routed | -0.86 / +30.7% | -0.54 [-1.09, -0.04] | 62.8% | MNv3-L 63%, MViT-S 37% | +29.5% | -0.21 [-0.56, +0.18] | -0.19 | +0.95 / -42.8% | - |
| 32 | energy | tiny B good sets d=0.05 | sub (t=0.99) | forced | -0.40 / -143.2% | -0.22 [-0.57, +0.14] | 33.6% | MViT-S 66%, MNv3-L 18%, R18 11%, R50 2%, EffB0 2% | -147.5% | +0.39 [+0.08, +0.69] | +0.19 | +0.07 / -58.6% | - |
| 32 | energy | tiny B good sets d=0.05 | sub | fallback -> MViT-S | +0.00 / +0.0% | +0.00 [+0.00, +0.00] | 0.0% | MViT-S 100% | -0.0% | - | - | - | - |
| 32 | latency | cascade MNv3-L->MViT-S | cascade (cascade escalate=0.9) | forced | -0.05 / -75.2% | +0.01 [+0.00, +0.03] | 10.2% | MViT-S 90%, MNv3-L 10% | -75.1% | +0.16 [+0.12, +0.20] | +0.07 | - | - |
| 32 | latency | cascade MNv3-L->MViT-S | cascade | fallback -> MViT-S | +0.00 / +0.0% | +0.00 [+0.00, +0.00] | 0.0% | MViT-S 100% | -0.0% | - | - | - | - |
| 32 | latency | r8w2 A kmeans-acc20 | batch (delta=0.0) | forced | -0.49 / -15.3% | -0.29 [-0.65, +0.08] | 28.2% | MViT-S 72%, MNv3-L 28% | -15.1% | -0.11 [-0.41, +0.20] | -0.14 | +0.08 / -88.0% | - |
| 32 | latency | r8w2 A kmeans-acc20 | batch | fallback -> MViT-S | +0.00 / +0.0% | +0.00 [+0.00, +0.00] | 0.0% | MViT-S 100% | -0.0% | - | - | - | - |
| 32 | latency | r8w2 A kmeans-acc20 | sub (delta=0.0) | forced | -0.69 / -271.1% | -0.18 [-0.77, +0.38] | 68.9% | MNv3-L 47%, MViT-S 31%, R34 9%, R18 6%, R50 5%, EffB0 1% | -276.2% | +0.61 [+0.17, +1.01] | +0.49 | +1.20 / -87.0% | - |
| 32 | latency | r8w2 A kmeans-acc20 | sub | fallback -> MViT-S | +0.00 / +0.0% | +0.00 [+0.00, +0.00] | 0.0% | MViT-S 100% | -0.0% | - | - | - | - |
| 32 | latency | r8w2 A spectral-conf10 | batch (delta=0.0) | forced | -0.40 / -14.5% | -0.48 [-0.82, -0.14] | 28.8% | MViT-S 71%, MNv3-L 29% | -14.8% | -0.29 [-0.61, +0.02] | -0.32 | +0.08 / -87.7% | - |
| 32 | latency | r8w2 A spectral-conf10 | batch | fallback -> MViT-S | +0.00 / +0.0% | +0.00 [+0.00, +0.00] | 0.0% | MViT-S 100% | -0.0% | - | - | - | - |
| 32 | latency | r8w2 A spectral-conf10 | sub (delta=0.03) | forced | -0.79 / -120.9% | -0.79 [-1.50, -0.11] | 100.0% | R18 45%, R34 26%, MNv3-L 24%, R50 5% | -119.6% | +0.89 [+0.48, +1.32] | +0.89 | -0.55 / +22.7% | - |
| 32 | latency | r8w2 A spectral-conf10 | sub | fallback -> MViT-S | +0.00 / +0.0% | +0.00 [+0.00, +0.00] | 0.0% | MViT-S 100% | -0.0% | - | - | - | - |
| 32 | latency | r8w2 A superclass20 | batch (delta=0.0) | forced | -0.37 / -13.0% | -0.41 [-0.77, -0.07] | 31.7% | MViT-S 68%, MNv3-L 32% | -13.6% | -0.21 [-0.50, +0.12] | -0.24 | +0.07 / -90.4% | - |
| 32 | latency | r8w2 A superclass20 | batch | fallback -> MViT-S | +0.00 / +0.0% | +0.00 [+0.00, +0.00] | 0.0% | MViT-S 100% | -0.0% | - | - | - | - |
| 32 | latency | r8w2 A superclass20 | sub (delta=0.0) | forced | -0.80 / -221.3% | -0.35 [-0.81, +0.11] | 56.6% | MViT-S 43%, MNv3-L 28%, R34 17%, R18 10%, EffB0 1% | -224.0% | +0.52 [+0.15, +0.90] | +0.43 | +0.67 / -87.9% | - |
| 32 | latency | r8w2 A superclass20 | sub | fallback -> MViT-S | +0.00 / +0.0% | +0.00 [+0.00, +0.00] | 0.0% | MViT-S 100% | -0.0% | - | - | - | - |
| 32 | latency | r8w2 B good sets d=0 | batch (t=0.57) | forced | -0.87 / -1.2% | -0.42 [-0.99, +0.13] | 56.7% | MNv3-L 54%, MViT-S 43%, EffB0 1% | -2.9% | -0.11 [-0.47, +0.26] | -0.09 | +0.70 / -88.0% | - |
| 32 | latency | r8w2 B good sets d=0 | batch | fallback -> MViT-S | +0.00 / +0.0% | +0.00 [+0.00, +0.00] | 0.0% | MViT-S 100% | -0.0% | - | - | - | - |
| 32 | latency | r8w2 B good sets d=0 | sub (t=0.99) | forced | +0.00 / -122.2% | +0.08 [-0.02, +0.18] | 6.9% | MViT-S 93%, R34 3%, MNv3-L 2%, R50 1% | -136.0% | +0.25 [+0.15, +0.35] | +0.20 | +0.00 / -75.0% | - |
| 32 | latency | r8w2 B good sets d=0 | sub | fallback -> MViT-S | +0.00 / +0.0% | +0.00 [+0.00, +0.00] | 0.0% | MViT-S 100% | -0.0% | - | - | - | - |
| 32 | latency | r8w2 B good sets d=0.02 | batch (t=0.69) | routed | -0.97 / +2.8% | -0.54 [-1.15, +0.06] | 71.8% | MNv3-L 68%, MViT-S 28%, EffB0 3% | +3.3% | -0.11 [-0.44, +0.22] | -0.13 | +1.35 / -89.6% | - |
| 32 | latency | r8w2 B good sets d=0.02 | sub (t=0.99) | forced | +0.00 / -187.7% | -0.03 [-0.20, +0.14] | 14.8% | MViT-S 85%, MNv3-L 7%, R34 4%, R50 1%, R18 1%, EffB0 1% | -194.9% | +0.29 [+0.12, +0.46] | +0.19 | +0.01 / -80.0% | - |
| 32 | latency | r8w2 B good sets d=0.02 | sub | fallback -> MViT-S | +0.00 / +0.0% | +0.00 [+0.00, +0.00] | 0.0% | MViT-S 100% | -0.0% | - | - | - | - |
| 32 | latency | r8w2 B good sets d=0.05 | batch (t=0.91) | routed | -0.92 / +0.8% | -0.55 [-1.11, -0.01] | 67.3% | MNv3-L 65%, MViT-S 33%, EffB0 2% | +1.4% | -0.21 [-0.59, +0.21] | -0.17 | +1.23 / -85.5% | - |
| 32 | latency | r8w2 B good sets d=0.05 | sub (t=1.0) | forced | +0.00 / -28.2% | +0.00 [+0.00, +0.00] | 0.0% | MViT-S 100% | -27.3% | +0.00 [+0.00, +0.00] | -0.00 | +0.00 / -86.4% | - |
| 32 | latency | r8w2 B good sets d=0.05 | sub | fallback -> MViT-S | +0.00 / +0.0% | +0.00 [+0.00, +0.00] | 0.0% | MViT-S 100% | -0.0% | - | - | - | - |
| 32 | latency | tiny A kmeans-acc20 | batch (delta=0.0) | forced | -0.27 / -15.7% | -0.20 [-0.50, +0.08] | 22.4% | MViT-S 78%, MNv3-L 22% | -12.9% | -0.06 [-0.34, +0.22] | -0.08 | +0.04 / -86.0% | - |
| 32 | latency | tiny A kmeans-acc20 | batch | fallback -> MViT-S | +0.00 / +0.0% | +0.00 [+0.00, +0.00] | 0.0% | MViT-S 100% | -0.0% | - | - | - | - |
| 32 | latency | tiny A kmeans-acc20 | sub (delta=0.025) | forced | -0.24 / -180.5% | -1.26 [-1.99, -0.59] | 97.9% | R18 42%, R34 27%, MNv3-L 26%, R50 2%, MViT-S 2% | -175.9% | +0.36 [-0.01, +0.70] | +0.36 | -0.11 / -39.2% | - |
| 32 | latency | tiny A kmeans-acc20 | sub | fallback -> MViT-S | +0.00 / +0.0% | +0.00 [+0.00, +0.00] | 0.0% | MViT-S 100% | -0.0% | - | - | - | - |
| 32 | latency | tiny A spectral-conf10 | batch (delta=0.0) | forced | -0.37 / -13.2% | -0.39 [-0.72, -0.07] | 23.1% | MViT-S 77%, MNv3-L 23% | -12.6% | -0.26 [-0.55, +0.02] | -0.26 | +0.03 / -86.0% | - |
| 32 | latency | tiny A spectral-conf10 | batch | fallback -> MViT-S | +0.00 / +0.0% | +0.00 [+0.00, +0.00] | 0.0% | MViT-S 100% | -0.0% | - | - | - | - |
| 32 | latency | tiny A spectral-conf10 | sub (delta=0.005) | forced | -0.30 / -180.3% | +0.13 [-0.39, +0.66] | 54.9% | MViT-S 45%, MNv3-L 31%, R18 16%, R34 8% | -181.8% | +0.97 [+0.58, +1.37] | +0.87 | +0.59 / -88.9% | - |
| 32 | latency | tiny A spectral-conf10 | sub | fallback -> MViT-S | +0.00 / +0.0% | +0.00 [+0.00, +0.00] | 0.0% | MViT-S 100% | -0.0% | - | - | - | - |
| 32 | latency | tiny A superclass20 | batch (delta=0.0) | forced | -0.31 / -13.3% | -0.38 [-0.74, -0.06] | 26.9% | MViT-S 73%, MNv3-L 27% | -10.9% | -0.22 [-0.51, +0.08] | -0.23 | +0.08 / -87.6% | - |
| 32 | latency | tiny A superclass20 | batch | fallback -> MViT-S | +0.00 / +0.0% | +0.00 [+0.00, +0.00] | 0.0% | MViT-S 100% | -0.0% | - | - | - | - |
| 32 | latency | tiny A superclass20 | sub (delta=0.02) | forced | -0.80 / -186.4% | -0.65 [-1.37, +0.11] | 97.2% | MNv3-L 42%, R18 35%, R34 17%, R50 4%, MViT-S 3% | -187.5% | +0.72 [+0.31, +1.15] | +0.73 | +0.15 / -57.6% | - |
| 32 | latency | tiny A superclass20 | sub | fallback -> MViT-S | +0.00 / +0.0% | +0.00 [+0.00, +0.00] | 0.0% | MViT-S 100% | -0.0% | - | - | - | - |
| 32 | latency | tiny B good sets d=0 | batch (t=0.55) | routed | -0.99 / +7.9% | -0.53 [-1.19, +0.13] | 76.0% | MNv3-L 75%, MViT-S 24% | +10.1% | -0.14 [-0.45, +0.16] | -0.11 | +1.57 / -95.7% | - |
| 32 | latency | tiny B good sets d=0 | sub (t=0.99) | forced | +0.00 / -31.6% | +0.01 [+0.00, +0.03] | 0.3% | MViT-S 100% | -29.2% | +0.02 [+0.01, +0.04] | +0.01 | +0.00 / -86.2% | - |
| 32 | latency | tiny B good sets d=0 | sub | fallback -> MViT-S | +0.00 / +0.0% | +0.00 [+0.00, +0.00] | 0.0% | MViT-S 100% | -0.0% | - | - | - | - |
| 32 | latency | tiny B good sets d=0.02 | batch (t=0.69) | routed | -0.92 / +5.6% | -0.36 [-0.96, +0.35] | 74.7% | MNv3-L 73%, MViT-S 25%, EffB0 1% | +9.4% | +0.03 [-0.30, +0.37] | +0.06 | +1.50 / -92.3% | - |
| 32 | latency | tiny B good sets d=0.02 | sub (t=0.99) | forced | +0.05 / -59.1% | +0.06 [+0.00, +0.12] | 1.9% | MViT-S 98%, MNv3-L 1% | -60.2% | +0.11 [+0.05, +0.17] | +0.08 | +0.00 / -81.6% | - |
| 32 | latency | tiny B good sets d=0.02 | sub | fallback -> MViT-S | +0.00 / +0.0% | +0.00 [+0.00, +0.00] | 0.0% | MViT-S 100% | -0.0% | - | - | - | - |
| 32 | latency | tiny B good sets d=0.05 | batch (t=0.91) | routed | -0.86 / +5.5% | -0.54 [-1.06, -0.04] | 62.8% | MNv3-L 63%, MViT-S 37% | +4.5% | -0.21 [-0.56, +0.18] | -0.19 | +0.95 / -83.8% | - |
| 32 | latency | tiny B good sets d=0.05 | sub (t=0.99) | forced | -0.40 / -206.9% | -0.21 [-0.54, +0.12] | 33.6% | MViT-S 66%, MNv3-L 18%, R18 11%, R50 3%, EffB0 1% | -216.7% | +0.40 [+0.08, +0.70] | +0.20 | +0.07 / -91.0% | - |
| 32 | latency | tiny B good sets d=0.05 | sub | fallback -> MViT-S | +0.00 / +0.0% | +0.00 [+0.00, +0.00] | 0.0% | MViT-S 100% | -0.0% | - | - | - | - |
| 64 | energy | cascade MNv3-L->MViT-S | cascade (cascade escalate=0.15) | forced | +0.56 / -4.7% | +1.41 [+0.89, +1.94] | 83.9% | MNv3-L 84%, MViT-S 16% | -5.3% | +2.38 [+2.02, +2.75] | +1.87 | - | - |
| 64 | energy | cascade MNv3-L->MViT-S | cascade | fallback -> MViT-S | +0.00 / +0.0% | +0.00 [+0.00, +0.00] | 0.0% | MViT-S 100% | +0.0% | - | - | - | - |
| 64 | energy | r8w2 A kmeans-acc20 | batch (delta=0.0) | routed | -0.30 / +2.5% | -0.34 [-0.68, -0.06] | 18.6% | MViT-S 81%, MNv3-L 19% | +2.5% | -0.23 [-0.54, +0.04] | -0.24 | +0.03 / -29.0% | - |
| 64 | energy | r8w2 A kmeans-acc20 | sub (delta=0.0) | forced | -0.69 / -118.7% | -0.05 [-0.63, +0.52] | 64.8% | MNv3-L 48%, MViT-S 35%, R18 6%, EffB0 5%, R34 5% | -123.5% | +0.70 [+0.30, +1.09] | +0.53 | +1.04 / -18.2% | - |
| 64 | energy | r8w2 A kmeans-acc20 | sub | fallback -> MViT-S | +0.00 / +0.0% | +0.00 [+0.00, +0.00] | 0.0% | MViT-S 100% | +0.0% | - | - | - | - |
| 64 | energy | r8w2 A spectral-conf10 | batch (delta=0.0) | routed | -0.23 / +4.2% | -0.15 [-0.47, +0.15] | 17.9% | MViT-S 82%, MNv3-L 18% | +2.2% | -0.06 [-0.34, +0.21] | -0.05 | +0.03 / -29.9% | - |
| 64 | energy | r8w2 A spectral-conf10 | sub (delta=0.005) | forced | -0.05 / -35.1% | -0.04 [-0.53, +0.43] | 52.4% | MViT-S 48%, MNv3-L 33%, R18 20% | -36.1% | +0.75 [+0.39, +1.14] | +0.60 | +0.51 / -17.6% | - |
| 64 | energy | r8w2 A spectral-conf10 | sub | fallback -> MViT-S | +0.00 / +0.0% | +0.00 [+0.00, +0.00] | 0.0% | MViT-S 100% | +0.0% | - | - | - | - |
| 64 | energy | r8w2 A superclass20 | batch (delta=0.0) | routed | -0.35 / +5.7% | -0.15 [-0.50, +0.21] | 21.2% | MViT-S 79%, MNv3-L 21% | +3.5% | -0.04 [-0.34, +0.25] | -0.03 | +0.02 / -27.7% | - |
| 64 | energy | r8w2 A superclass20 | sub (delta=0.025) | forced | -0.94 / -71.2% | -0.72 [-1.54, +0.05] | 94.3% | MNv3-L 53%, R18 39%, MViT-S 6%, EffB0 2% | -74.1% | +0.56 [+0.15, +0.95] | +0.52 | +0.48 / -6.7% | - |
| 64 | energy | r8w2 A superclass20 | sub | fallback -> MViT-S | +0.00 / +0.0% | +0.00 [+0.00, +0.00] | 0.0% | MViT-S 100% | +0.0% | - | - | - | - |
| 64 | energy | r8w2 B good sets d=0 | batch (t=0.56) | routed | -0.85 / +24.8% | -0.74 [-1.36, -0.17] | 68.6% | MNv3-L 65%, MViT-S 31%, EffB0 3% | +23.3% | -0.35 [-0.71, +0.02] | -0.34 | +1.23 / -17.8% | - |
| 64 | energy | r8w2 B good sets d=0 | sub (t=0.99) | forced | +0.00 / -99.0% | +0.09 [+0.00, +0.19] | 5.9% | MViT-S 94%, MNv3-L 3%, R34 2% | -107.5% | +0.23 [+0.13, +0.32] | +0.16 | +0.00 / -41.9% | - |
| 64 | energy | r8w2 B good sets d=0 | sub | fallback -> MViT-S | +0.00 / +0.0% | +0.00 [+0.00, +0.00] | 0.0% | MViT-S 100% | +0.0% | - | - | - | - |
| 64 | energy | r8w2 B good sets d=0.02 | batch (t=0.69) | routed | -0.88 / +26.5% | -0.57 [-1.10, -0.01] | 75.0% | MNv3-L 74%, MViT-S 25% | +26.4% | -0.12 [-0.49, +0.26] | -0.15 | +1.55 / -15.8% | - |
| 64 | energy | r8w2 B good sets d=0.02 | sub (t=0.99) | forced | -0.10 / -103.1% | +0.02 [-0.11, +0.15] | 13.8% | MViT-S 86%, MNv3-L 8%, R34 3%, EffB0 1%, R18 1% | -107.6% | +0.31 [+0.17, +0.44] | +0.17 | +0.00 / -30.8% | - |
| 64 | energy | r8w2 B good sets d=0.02 | sub | fallback -> MViT-S | +0.00 / +0.0% | +0.00 [+0.00, +0.00] | 0.0% | MViT-S 100% | +0.0% | - | - | - | - |
| 64 | energy | r8w2 B good sets d=0.05 | batch (t=0.91) | routed | -0.69 / +22.7% | -0.60 [-1.21, +0.03] | 74.4% | MNv3-L 74%, MViT-S 26% | +26.2% | -0.20 [-0.53, +0.14] | -0.19 | +1.51 / -16.4% | - |
| 64 | energy | r8w2 B good sets d=0.05 | sub (t=0.99) | forced | -0.44 / -127.9% | -0.36 [-0.83, +0.12] | 54.2% | MViT-S 46%, MNv3-L 25%, R18 24%, EffB0 2%, R34 2%, Shuf 1% | -127.3% | +0.79 [+0.41, +1.15] | +0.54 | +0.58 / -17.8% | - |
| 64 | energy | r8w2 B good sets d=0.05 | sub | fallback -> MViT-S | +0.00 / +0.0% | +0.00 [+0.00, +0.00] | 0.0% | MViT-S 100% | +0.0% | - | - | - | - |
| 64 | energy | tiny A kmeans-acc20 | batch (delta=0.0) | routed | -0.12 / +2.6% | -0.17 [-0.38, +0.05] | 9.0% | MViT-S 91%, MNv3-L 9% | +3.6% | -0.13 [-0.34, +0.07] | -0.12 | +0.01 / -36.6% | - |
| 64 | energy | tiny A kmeans-acc20 | sub (delta=0.025) | forced | -0.94 / -79.0% | -0.97 [-1.80, -0.19] | 96.0% | MNv3-L 53%, R18 40%, MViT-S 4%, Shuf 2%, EffB0 1% | -78.3% | +0.35 [-0.03, +0.76] | +0.44 | +0.28 / -4.7% | - |
| 64 | energy | tiny A kmeans-acc20 | sub | fallback -> MViT-S | +0.00 / +0.0% | +0.00 [+0.00, +0.00] | 0.0% | MViT-S 100% | +0.0% | - | - | - | - |
| 64 | energy | tiny A spectral-conf10 | batch (delta=0.0) | routed | -0.15 / +5.0% | -0.08 [-0.30, +0.13] | 9.0% | MViT-S 91%, MNv3-L 9% | +3.6% | -0.03 [-0.23, +0.18] | -0.03 | +0.01 / -36.6% | - |
| 64 | energy | tiny A spectral-conf10 | sub (delta=0.005) | forced | -0.39 / -27.6% | +0.07 [-0.47, +0.57] | 54.8% | MViT-S 45%, MNv3-L 39%, R18 16% | -27.8% | +0.82 [+0.40, +1.19] | +0.65 | +0.59 / -18.2% | - |
| 64 | energy | tiny A spectral-conf10 | sub | fallback -> MViT-S | +0.00 / +0.0% | +0.00 [+0.00, +0.00] | 0.0% | MViT-S 100% | +0.0% | - | - | - | - |
| 64 | energy | tiny A superclass20 | batch (delta=0.0) | routed | -0.16 / +5.3% | -0.06 [-0.31, +0.16] | 13.5% | MViT-S 87%, MNv3-L 13% | +5.6% | +0.01 [-0.24, +0.23] | +0.01 | +0.00 / -31.1% | - |
| 64 | energy | tiny A superclass20 | sub (delta=0.005) | forced | -0.89 / -75.9% | -0.24 [-0.78, +0.30] | 60.1% | MNv3-L 42%, MViT-S 40%, R18 15%, R34 3% | -71.5% | +0.55 [+0.19, +0.90] | +0.40 | +0.89 / -17.8% | - |
| 64 | energy | tiny A superclass20 | sub | fallback -> MViT-S | +0.00 / +0.0% | +0.00 [+0.00, +0.00] | 0.0% | MViT-S 100% | +0.0% | - | - | - | - |
| 64 | energy | tiny B good sets d=0 | batch (t=0.56) | routed | -0.90 / +27.5% | -0.34 [-0.92, +0.20] | 71.8% | MNv3-L 72%, MViT-S 28% | +30.4% | +0.07 [-0.33, +0.44] | +0.05 | +1.36 / -18.9% | - |
| 64 | energy | tiny B good sets d=0 | sub (t=0.99) | forced | +0.00 / -12.8% | +0.01 [+0.00, +0.03] | 0.3% | MViT-S 100% | -9.6% | +0.02 [+0.01, +0.04] | +0.01 | +0.00 / -42.9% | - |
| 64 | energy | tiny B good sets d=0 | sub | fallback -> MViT-S | +0.00 / +0.0% | +0.00 [+0.00, +0.00] | 0.0% | MViT-S 100% | +0.0% | - | - | - | - |
| 64 | energy | tiny B good sets d=0.02 | batch (t=0.69) | routed | -0.82 / +29.8% | -0.58 [-1.28, +0.12] | 84.0% | MNv3-L 84%, MViT-S 16% | +35.6% | -0.09 [-0.36, +0.15] | -0.12 | +1.45 / -5.2% | - |
| 64 | energy | tiny B good sets d=0.02 | sub (t=0.99) | forced | +0.05 / -44.9% | +0.06 [+0.00, +0.12] | 1.8% | MViT-S 98%, MNv3-L 1% | -49.1% | +0.11 [+0.05, +0.17] | +0.08 | +0.00 / -40.6% | - |
| 64 | energy | tiny B good sets d=0.02 | sub | fallback -> MViT-S | +0.00 / +0.0% | +0.00 [+0.00, +0.00] | 0.0% | MViT-S 100% | +0.0% | - | - | - | - |
| 64 | energy | tiny B good sets d=0.05 | batch (t=0.91) | routed | -0.94 / +30.6% | -0.15 [-0.82, +0.48] | 70.5% | MNv3-L 71%, MViT-S 29% | +29.8% | +0.23 [-0.10, +0.60] | +0.24 | +1.27 / -18.1% | - |
| 64 | energy | tiny B good sets d=0.05 | sub (t=0.99) | forced | -0.34 / -65.0% | -0.17 [-0.49, +0.14] | 31.1% | MViT-S 69%, MNv3-L 18%, R18 11%, EffB0 2% | -63.3% | +0.40 [+0.13, +0.69] | +0.22 | +0.07 / -24.1% | - |
| 64 | energy | tiny B good sets d=0.05 | sub | fallback -> MViT-S | +0.00 / +0.0% | +0.00 [+0.00, +0.00] | 0.0% | MViT-S 100% | +0.0% | - | - | - | - |
| 64 | latency | cascade MNv3-L->MViT-S | cascade (cascade escalate=0.45) | forced | +0.45 / -31.1% | +0.58 [+0.36, +0.84] | 54.4% | MNv3-L 54%, MViT-S 46% | -32.0% | +1.52 [+1.25, +1.82] | +0.88 | - | - |
| 64 | latency | cascade MNv3-L->MViT-S | cascade | fallback -> MViT-S | +0.00 / +0.0% | +0.00 [+0.00, +0.00] | 0.0% | MViT-S 100% | +0.0% | - | - | - | - |
| 64 | latency | r8w2 A kmeans-acc20 | batch (delta=0.0) | forced | -0.30 / -2.4% | -0.34 [-0.66, -0.03] | 18.6% | MViT-S 81%, MNv3-L 19% | -2.4% | -0.23 [-0.51, +0.05] | -0.24 | +0.03 / -42.5% | - |
| 64 | latency | r8w2 A kmeans-acc20 | batch | fallback -> MViT-S | +0.00 / +0.0% | +0.00 [+0.00, +0.00] | 0.0% | MViT-S 100% | +0.0% | - | - | - | - |
| 64 | latency | r8w2 A kmeans-acc20 | sub (delta=0.0) | forced | -0.69 / -172.1% | -0.05 [-0.65, +0.50] | 64.8% | MNv3-L 48%, MViT-S 35%, R18 6%, EffB0 5%, R34 5% | -180.2% | +0.70 [+0.32, +1.11] | +0.53 | +1.04 / -37.0% | - |
| 64 | latency | r8w2 A kmeans-acc20 | sub | fallback -> MViT-S | +0.00 / +0.0% | +0.00 [+0.00, +0.00] | 0.0% | MViT-S 100% | +0.0% | - | - | - | - |
| 64 | latency | r8w2 A spectral-conf10 | batch (delta=0.0) | forced | -0.23 / -0.3% | -0.15 [-0.46, +0.16] | 17.9% | MViT-S 82%, MNv3-L 18% | -2.7% | -0.06 [-0.35, +0.22] | -0.05 | +0.03 / -42.6% | - |
| 64 | latency | r8w2 A spectral-conf10 | batch | fallback -> MViT-S | +0.00 / +0.0% | +0.00 [+0.00, +0.00] | 0.0% | MViT-S 100% | +0.0% | - | - | - | - |
| 64 | latency | r8w2 A spectral-conf10 | sub (delta=0.005) | forced | -0.05 / -58.9% | -0.04 [-0.54, +0.42] | 52.4% | MViT-S 48%, MNv3-L 33%, R18 20% | -59.5% | +0.75 [+0.37, +1.09] | +0.60 | +0.51 / -31.2% | - |
| 64 | latency | r8w2 A spectral-conf10 | sub | fallback -> MViT-S | +0.00 / +0.0% | +0.00 [+0.00, +0.00] | 0.0% | MViT-S 100% | +0.0% | - | - | - | - |
| 64 | latency | r8w2 A superclass20 | batch (delta=0.0) | routed | -0.35 / +1.6% | -0.15 [-0.50, +0.17] | 21.2% | MViT-S 79%, MNv3-L 21% | -1.1% | -0.04 [-0.32, +0.26] | -0.03 | +0.02 / -41.5% | - |
| 64 | latency | r8w2 A superclass20 | sub (delta=0.025) | forced | -0.94 / -112.2% | -0.72 [-1.46, +0.00] | 94.3% | MNv3-L 53%, R18 39%, MViT-S 6%, EffB0 2% | -114.5% | +0.56 [+0.20, +0.96] | +0.52 | +0.48 / -40.8% | - |
| 64 | latency | r8w2 A superclass20 | sub | fallback -> MViT-S | +0.00 / +0.0% | +0.00 [+0.00, +0.00] | 0.0% | MViT-S 100% | +0.0% | - | - | - | - |
| 64 | latency | r8w2 B good sets d=0 | batch (t=0.56) | routed | -0.85 / +24.8% | -0.74 [-1.30, -0.18] | 68.6% | MNv3-L 65%, MViT-S 31%, EffB0 3% | +22.8% | -0.35 [-0.73, +0.05] | -0.34 | +1.23 / -38.8% | - |
| 64 | latency | r8w2 B good sets d=0 | sub (t=0.99) | forced | +0.00 / -110.0% | +0.09 [+0.00, +0.19] | 5.9% | MViT-S 94%, MNv3-L 3%, R34 2% | -118.8% | +0.23 [+0.13, +0.32] | +0.16 | +0.00 / -51.7% | - |
| 64 | latency | r8w2 B good sets d=0 | sub | fallback -> MViT-S | +0.00 / +0.0% | +0.00 [+0.00, +0.00] | 0.0% | MViT-S 100% | +0.0% | - | - | - | - |
| 64 | latency | r8w2 B good sets d=0.02 | batch (t=0.69) | routed | -0.88 / +26.7% | -0.57 [-1.14, -0.07] | 75.0% | MNv3-L 74%, MViT-S 25% | +26.7% | -0.12 [-0.53, +0.25] | -0.15 | +1.55 / -40.1% | - |
| 64 | latency | r8w2 B good sets d=0.02 | sub (t=0.99) | forced | -0.10 / -139.1% | +0.02 [-0.11, +0.16] | 13.8% | MViT-S 86%, MNv3-L 8%, R34 3%, EffB0 1%, R18 1% | -145.3% | +0.31 [+0.17, +0.45] | +0.17 | +0.00 / -44.4% | - |
| 64 | latency | r8w2 B good sets d=0.02 | sub | fallback -> MViT-S | +0.00 / +0.0% | +0.00 [+0.00, +0.00] | 0.0% | MViT-S 100% | +0.0% | - | - | - | - |
| 64 | latency | r8w2 B good sets d=0.05 | batch (t=0.91) | routed | -0.69 / +22.1% | -0.60 [-1.22, +0.07] | 74.4% | MNv3-L 74%, MViT-S 26% | +26.5% | -0.20 [-0.52, +0.12] | -0.19 | +1.51 / -39.7% | - |
| 64 | latency | r8w2 B good sets d=0.05 | sub (t=0.99) | forced | -0.44 / -165.7% | -0.37 [-0.86, +0.10] | 54.2% | MViT-S 46%, MNv3-L 25%, R18 24%, EffB0 2%, R34 2% | -168.0% | +0.75 [+0.39, +1.14] | +0.50 | +0.58 / -32.8% | - |
| 64 | latency | r8w2 B good sets d=0.05 | sub | fallback -> MViT-S | +0.00 / +0.0% | +0.00 [+0.00, +0.00] | 0.0% | MViT-S 100% | +0.0% | - | - | - | - |
| 64 | latency | tiny A kmeans-acc20 | batch (delta=0.0) | forced | -0.12 / -5.0% | -0.17 [-0.39, +0.03] | 9.0% | MViT-S 91%, MNv3-L 9% | -3.7% | -0.13 [-0.34, +0.06] | -0.12 | +0.01 / -48.1% | - |
| 64 | latency | tiny A kmeans-acc20 | batch | fallback -> MViT-S | +0.00 / +0.0% | +0.00 [+0.00, +0.00] | 0.0% | MViT-S 100% | +0.0% | - | - | - | - |
| 64 | latency | tiny A kmeans-acc20 | sub (delta=0.025) | forced | -0.99 / -100.1% | -0.96 [-1.71, -0.20] | 96.0% | MNv3-L 53%, R18 42%, MViT-S 4%, EffB0 1% | -94.1% | +0.31 [-0.08, +0.68] | +0.38 | +0.28 / -35.3% | - |
| 64 | latency | tiny A kmeans-acc20 | sub | fallback -> MViT-S | +0.00 / +0.0% | +0.00 [+0.00, +0.00] | 0.0% | MViT-S 100% | +0.0% | - | - | - | - |
| 64 | latency | tiny A spectral-conf10 | batch (delta=0.0) | forced | -0.15 / -2.1% | -0.08 [-0.30, +0.14] | 9.0% | MViT-S 91%, MNv3-L 9% | -3.7% | -0.03 [-0.26, +0.18] | -0.03 | +0.01 / -48.1% | - |
| 64 | latency | tiny A spectral-conf10 | batch | fallback -> MViT-S | +0.00 / +0.0% | +0.00 [+0.00, +0.00] | 0.0% | MViT-S 100% | +0.0% | - | - | - | - |
| 64 | latency | tiny A spectral-conf10 | sub (delta=0.005) | forced | -0.39 / -55.5% | +0.07 [-0.45, +0.56] | 54.8% | MViT-S 45%, MNv3-L 39%, R18 16% | -55.0% | +0.82 [+0.42, +1.23] | +0.65 | +0.59 / -32.9% | - |
| 64 | latency | tiny A spectral-conf10 | sub | fallback -> MViT-S | +0.00 / +0.0% | +0.00 [+0.00, +0.00] | 0.0% | MViT-S 100% | +0.0% | - | - | - | - |
| 64 | latency | tiny A superclass20 | batch (delta=0.0) | forced | -0.16 / -1.8% | -0.06 [-0.29, +0.19] | 13.5% | MViT-S 87%, MNv3-L 13% | -1.4% | +0.01 [-0.23, +0.25] | +0.01 | +0.00 / -44.5% | - |
| 64 | latency | tiny A superclass20 | batch | fallback -> MViT-S | +0.00 / +0.0% | +0.00 [+0.00, +0.00] | 0.0% | MViT-S 100% | +0.0% | - | - | - | - |
| 64 | latency | tiny A superclass20 | sub (delta=0.005) | forced | -0.89 / -113.9% | -0.24 [-0.76, +0.27] | 60.1% | MNv3-L 42%, MViT-S 40%, R18 15%, R34 3% | -105.2% | +0.55 [+0.19, +0.94] | +0.40 | +0.89 / -33.3% | - |
| 64 | latency | tiny A superclass20 | sub | fallback -> MViT-S | +0.00 / +0.0% | +0.00 [+0.00, +0.00] | 0.0% | MViT-S 100% | +0.0% | - | - | - | - |
| 64 | latency | tiny B good sets d=0 | batch (t=0.56) | routed | -0.90 / +25.3% | -0.34 [-0.92, +0.19] | 71.8% | MNv3-L 72%, MViT-S 28% | +28.8% | +0.07 [-0.30, +0.44] | +0.05 | +1.36 / -40.6% | - |
| 64 | latency | tiny B good sets d=0 | sub (t=0.99) | forced | +0.00 / -22.3% | +0.01 [+0.00, +0.03] | 0.3% | MViT-S 100% | -18.6% | +0.02 [+0.01, +0.04] | +0.01 | +0.00 / -57.9% | - |
| 64 | latency | tiny B good sets d=0 | sub | fallback -> MViT-S | +0.00 / +0.0% | +0.00 [+0.00, +0.00] | 0.0% | MViT-S 100% | +0.0% | - | - | - | - |
| 64 | latency | tiny B good sets d=0.02 | batch (t=0.69) | routed | -0.82 / +28.1% | -0.58 [-1.23, +0.11] | 84.0% | MNv3-L 84%, MViT-S 16% | +35.1% | -0.09 [-0.35, +0.17] | -0.12 | +1.45 / -37.3% | - |
| 64 | latency | tiny B good sets d=0.02 | sub (t=0.99) | forced | +0.05 / -56.6% | +0.06 [+0.00, +0.12] | 1.8% | MViT-S 98%, MNv3-L 1% | -59.7% | +0.11 [+0.04, +0.17] | +0.08 | +0.00 / -57.1% | - |
| 64 | latency | tiny B good sets d=0.02 | sub | fallback -> MViT-S | +0.00 / +0.0% | +0.00 [+0.00, +0.00] | 0.0% | MViT-S 100% | +0.0% | - | - | - | - |
| 64 | latency | tiny B good sets d=0.05 | batch (t=0.91) | routed | -0.94 / +29.0% | -0.15 [-0.75, +0.49] | 70.5% | MNv3-L 71%, MViT-S 29% | +28.1% | +0.23 [-0.08, +0.55] | +0.24 | +1.27 / -39.9% | - |
| 64 | latency | tiny B good sets d=0.05 | sub (t=0.99) | forced | -0.34 / -109.6% | -0.17 [-0.48, +0.13] | 31.1% | MViT-S 69%, MNv3-L 18%, R18 11%, EffB0 2% | -110.3% | +0.40 [+0.12, +0.68] | +0.22 | +0.07 / -38.3% | - |
| 64 | latency | tiny B good sets d=0.05 | sub | fallback -> MViT-S | +0.00 / +0.0% | +0.00 [+0.00, +0.00] | 0.0% | MViT-S 100% | +0.0% | - | - | - | - |
| 128 | energy | cascade MNv3-L->MViT-S | cascade (cascade escalate=0.05) | routed | -0.66 / +37.2% | +0.41 [-0.20, +1.08] | 94.9% | MNv3-L 95%, MViT-S 5% | +36.1% | +1.14 [+0.87, +1.42] | +0.93 | - | - |
| 128 | energy | r8w2 A kmeans-acc20 | batch (delta=0.0) | routed | -0.18 / +0.6% | +0.04 [-0.23, +0.27] | 15.4% | MViT-S 85%, MNv3-L 15% | +3.0% | +0.13 [-0.11, +0.37] | +0.12 | +0.03 / -12.6% | - |
| 128 | energy | r8w2 A kmeans-acc20 | sub (delta=0.0) | forced | -0.62 / -25.7% | -0.06 [-0.46, +0.37] | 64.9% | MNv3-L 55%, MViT-S 35%, EffB0 5%, R34 5% | -26.3% | +0.61 [+0.27, +0.96] | +0.41 | +1.05 / +27.0% | - |
| 128 | energy | r8w2 A kmeans-acc20 | sub | fallback -> MViT-S | +0.00 / +0.0% | +0.00 [+0.00, +0.00] | 0.0% | MViT-S 100% | -0.0% | - | - | - | - |
| 128 | energy | r8w2 A spectral-conf10 | batch (delta=0.0) | routed | -0.17 / +1.0% | -0.01 [-0.28, +0.23] | 11.5% | MViT-S 88%, MNv3-L 12% | +0.4% | +0.07 [-0.20, +0.29] | +0.05 | +0.01 / -20.5% | - |
| 128 | energy | r8w2 A spectral-conf10 | sub (delta=0.01) | routed | -0.94 / +29.5% | -0.02 [-0.59, +0.58] | 72.5% | MNv3-L 73%, MViT-S 27% | +29.2% | +0.47 [+0.11, +0.79] | +0.38 | +1.41 / +30.4% | - |
| 128 | energy | r8w2 A superclass20 | batch (delta=0.0) | routed | -0.25 / +4.5% | -0.01 [-0.29, +0.25] | 12.8% | MViT-S 87%, MNv3-L 13% | +1.3% | +0.08 [-0.20, +0.34] | +0.06 | +0.00 / -20.2% | - |
| 128 | energy | r8w2 A superclass20 | sub (delta=0.0) | forced | -0.88 / -21.9% | -0.28 [-0.80, +0.25] | 55.7% | MNv3-L 45%, MViT-S 44%, R34 5%, EffB0 5% | -21.9% | +0.32 [-0.11, +0.73] | +0.08 | +0.64 / +22.8% | - |
| 128 | energy | r8w2 A superclass20 | sub | fallback -> MViT-S | +0.00 / +0.0% | +0.00 [+0.00, +0.00] | 0.0% | MViT-S 100% | -0.0% | - | - | - | - |
| 128 | energy | r8w2 B good sets d=0 | batch (t=0.57) | routed | -0.96 / +39.3% | -0.08 [-0.68, +0.43] | 66.7% | MNv3-L 67%, MViT-S 33% | +38.3% | +0.33 [-0.03, +0.66] | +0.29 | +1.23 / +28.8% | - |
| 128 | energy | r8w2 B good sets d=0 | sub (t=0.77) | forced | -0.95 / -37.8% | -0.16 [-0.58, +0.29] | 50.2% | MViT-S 50%, MNv3-L 30%, EffB0 9%, R34 6%, R18 3%, Shuf 3% | -41.4% | +0.67 [+0.32, +1.01] | +0.39 | +0.44 / +15.3% | - |
| 128 | energy | r8w2 B good sets d=0 | sub | fallback -> MViT-S | +0.00 / +0.0% | +0.00 [+0.00, +0.00] | 0.0% | MViT-S 100% | -0.0% | - | - | - | - |
| 128 | energy | r8w2 B good sets d=0.02 | batch (t=0.7) | routed | -0.86 / +39.0% | -0.19 [-0.73, +0.36] | 70.5% | MNv3-L 71%, MViT-S 29% | +40.9% | +0.23 [-0.12, +0.56] | +0.20 | +1.27 / +30.7% | - |
| 128 | energy | r8w2 B good sets d=0.02 | sub (t=0.81) | forced | -0.85 / -40.7% | -0.30 [-0.78, +0.19] | 64.0% | MNv3-L 43%, MViT-S 36%, EffB0 6%, Shuf 5%, R34 5%, R18 4% | -42.8% | +0.82 [+0.47, +1.15] | +0.56 | +0.98 / +26.5% | - |
| 128 | energy | r8w2 B good sets d=0.02 | sub | fallback -> MViT-S | +0.00 / +0.0% | +0.00 [+0.00, +0.00] | 0.0% | MViT-S 100% | -0.0% | - | - | - | - |
| 128 | energy | r8w2 B good sets d=0.05 | batch (t=0.92) | routed | -0.70 / +22.2% | -0.15 [-0.69, +0.35] | 51.3% | MNv3-L 51%, MViT-S 49% | +27.7% | +0.16 [-0.18, +0.52] | +0.13 | +0.46 / +16.7% | - |
| 128 | energy | r8w2 B good sets d=0.05 | sub (t=0.99) | forced | -0.56 / -51.9% | -0.35 [-0.76, +0.07] | 54.2% | MViT-S 46%, MNv3-L 41%, R18 7%, EffB0 2%, R34 2%, Shuf 1% | -51.3% | +0.55 [+0.26, +0.84] | +0.25 | +0.58 / +20.7% | - |
| 128 | energy | r8w2 B good sets d=0.05 | sub | fallback -> MViT-S | +0.00 / +0.0% | +0.00 [+0.00, +0.00] | 0.0% | MViT-S 100% | -0.0% | - | - | - | - |
| 128 | energy | tiny A kmeans-acc20 | batch (delta=0.0) | forced | -0.03 / -0.3% | +0.05 [+0.00, +0.15] | 2.6% | MViT-S 97%, MNv3-L 3% | +0.2% | +0.06 [+0.01, +0.16] | +0.06 | +0.00 / -31.0% | - |
| 128 | energy | tiny A kmeans-acc20 | batch | fallback -> MViT-S | +0.00 / +0.0% | +0.00 [+0.00, +0.00] | 0.0% | MViT-S 100% | -0.0% | - | - | - | - |
| 128 | energy | tiny A kmeans-acc20 | sub (delta=0.0) | forced | -0.87 / -20.4% | -0.24 [-0.68, +0.17] | 56.3% | MNv3-L 53%, MViT-S 44%, EffB0 3% | -20.0% | +0.27 [-0.03, +0.62] | +0.08 | +0.67 / +23.1% | - |
| 128 | energy | tiny A kmeans-acc20 | sub | fallback -> MViT-S | +0.00 / +0.0% | +0.00 [+0.00, +0.00] | 0.0% | MViT-S 100% | -0.0% | - | - | - | - |
| 128 | energy | tiny A spectral-conf10 | batch (delta=0.0) | routed | -0.05 / +1.4% | +0.11 [+0.00, +0.26] | 6.4% | MViT-S 94%, MNv3-L 6% | +2.9% | +0.16 [+0.05, +0.29] | +0.15 | +0.00 / -23.0% | - |
| 128 | energy | tiny A spectral-conf10 | sub (delta=0.005) | routed | -0.54 / +18.9% | -0.04 [-0.55, +0.45] | 54.8% | MNv3-L 55%, MViT-S 45% | +19.1% | +0.43 [+0.05, +0.80] | +0.23 | +0.59 / +21.1% | - |
| 128 | energy | tiny A superclass20 | batch (delta=0.0) | routed | -0.07 / +0.6% | +0.05 [+0.00, +0.13] | 3.8% | MViT-S 96%, MNv3-L 4% | +1.1% | +0.07 [+0.01, +0.15] | +0.07 | +0.00 / -28.1% | - |
| 128 | energy | tiny A superclass20 | sub (delta=0.005) | forced | -0.70 / -6.5% | -0.19 [-0.67, +0.31] | 60.2% | MNv3-L 57%, MViT-S 40%, R34 3% | +0.3% | +0.34 [-0.03, +0.68] | +0.17 | +0.89 / +24.7% | - |
| 128 | energy | tiny A superclass20 | sub | fallback -> MViT-S | +0.00 / +0.0% | +0.00 [+0.00, +0.00] | 0.0% | MViT-S 100% | -0.0% | - | - | - | - |
| 128 | energy | tiny B good sets d=0 | batch (t=0.56) | routed | -0.97 / +46.5% | -0.42 [-1.01, +0.14] | 75.6% | MNv3-L 76%, MViT-S 24% | +50.4% | -0.03 [-0.34, +0.32] | -0.00 | +1.52 / +31.2% | - |
| 128 | energy | tiny B good sets d=0 | sub (t=0.99) | forced | +0.00 / -14.4% | +0.01 [+0.00, +0.03] | 0.3% | MViT-S 100% | -12.0% | +0.02 [+0.01, +0.04] | +0.02 | +0.00 / -32.5% | - |
| 128 | energy | tiny B good sets d=0 | sub | fallback -> MViT-S | +0.00 / +0.0% | +0.00 [+0.00, +0.00] | 0.0% | MViT-S 100% | -0.0% | - | - | - | - |
| 128 | energy | tiny B good sets d=0.02 | batch (t=0.7) | routed | -0.76 / +37.5% | -0.38 [-1.04, +0.19] | 76.9% | MNv3-L 77%, MViT-S 23% | +51.3% | +0.04 [-0.25, +0.36] | +0.04 | +1.57 / +31.6% | - |
| 128 | energy | tiny B good sets d=0.02 | sub (t=0.64) | forced | -0.40 / -31.3% | -0.39 [-0.94, +0.15] | 77.4% | MNv3-L 59%, MViT-S 23%, EffB0 8%, Shuf 5%, R34 3%, R18 2% | -34.7% | +0.58 [+0.21, +0.97] | +0.51 | +1.53 / +31.3% | - |
| 128 | energy | tiny B good sets d=0.02 | sub | fallback -> MViT-S | +0.00 / +0.0% | +0.00 [+0.00, +0.00] | 0.0% | MViT-S 100% | -0.0% | - | - | - | - |
| 128 | energy | tiny B good sets d=0.05 | batch (t=0.92) | routed | -0.43 / +19.8% | -0.19 [-0.61, +0.22] | 33.3% | MViT-S 67%, MNv3-L 33% | +21.4% | -0.00 [-0.35, +0.33] | -0.01 | +0.07 / +3.4% | - |
| 128 | energy | tiny B good sets d=0.05 | sub (t=0.99) | forced | -0.11 / -24.1% | -0.26 [-0.60, +0.09] | 31.2% | MViT-S 69%, MNv3-L 25%, R18 5%, EffB0 2% | -24.5% | +0.21 [-0.10, +0.50] | +0.00 | +0.07 / +2.8% | - |
| 128 | energy | tiny B good sets d=0.05 | sub | fallback -> MViT-S | +0.00 / +0.0% | +0.00 [+0.00, +0.00] | 0.0% | MViT-S 100% | -0.0% | - | - | - | - |
| 128 | latency | cascade MNv3-L->MViT-S | cascade (cascade escalate=0.25) | routed | +0.76 / +27.7% | +1.51 [+1.11, +1.93] | 74.0% | MNv3-L 74%, MViT-S 26% | +27.8% | +2.58 [+2.13, +3.02] | +1.92 | - | - |
| 128 | latency | r8w2 A kmeans-acc20 | batch (delta=0.0) | routed | -0.18 / +2.5% | +0.04 [-0.24, +0.27] | 15.4% | MViT-S 85%, MNv3-L 15% | +4.9% | +0.13 [-0.12, +0.35] | +0.12 | +0.03 / -15.8% | - |
| 128 | latency | r8w2 A kmeans-acc20 | sub (delta=0.0) | forced | -0.62 / -43.5% | -0.06 [-0.49, +0.34] | 64.9% | MNv3-L 55%, MViT-S 35%, EffB0 5%, R34 5% | -46.3% | +0.61 [+0.26, +0.97] | +0.41 | +1.05 / +24.2% | - |
| 128 | latency | r8w2 A kmeans-acc20 | sub | fallback -> MViT-S | +0.00 / +0.0% | +0.00 [+0.00, +0.00] | 0.0% | MViT-S 100% | +0.0% | - | - | - | - |
| 128 | latency | r8w2 A spectral-conf10 | batch (delta=0.0) | routed | -0.17 / +2.9% | -0.01 [-0.28, +0.22] | 11.5% | MViT-S 88%, MNv3-L 12% | +2.3% | +0.07 [-0.19, +0.29] | +0.05 | +0.01 / -19.1% | - |
| 128 | latency | r8w2 A spectral-conf10 | sub (delta=0.01) | routed | -0.94 / +29.1% | -0.02 [-0.61, +0.58] | 72.5% | MNv3-L 73%, MViT-S 27% | +28.3% | +0.47 [+0.11, +0.81] | +0.38 | +1.41 / +27.2% | - |
| 128 | latency | r8w2 A superclass20 | batch (delta=0.0) | routed | -0.25 / +6.3% | -0.01 [-0.29, +0.24] | 12.8% | MViT-S 87%, MNv3-L 13% | +3.1% | +0.08 [-0.19, +0.31] | +0.06 | +0.00 / -18.1% | - |
| 128 | latency | r8w2 A superclass20 | sub (delta=0.0) | forced | -0.88 / -41.8% | -0.28 [-0.80, +0.24] | 55.7% | MNv3-L 45%, MViT-S 44%, R34 5%, EffB0 5% | -41.4% | +0.32 [-0.11, +0.71] | +0.08 | +0.64 / +19.6% | - |
| 128 | latency | r8w2 A superclass20 | sub | fallback -> MViT-S | +0.00 / +0.0% | +0.00 [+0.00, +0.00] | 0.0% | MViT-S 100% | +0.0% | - | - | - | - |
| 128 | latency | r8w2 B good sets d=0 | batch (t=0.57) | routed | -0.96 / +40.3% | -0.08 [-0.67, +0.43] | 66.7% | MNv3-L 67%, MViT-S 33% | +39.2% | +0.33 [-0.01, +0.70] | +0.29 | +1.23 / +24.9% | - |
| 128 | latency | r8w2 B good sets d=0 | sub (t=0.99) | forced | +0.00 / -69.2% | +0.09 [+0.00, +0.18] | 5.9% | MViT-S 94%, MNv3-L 3%, R34 2% | -72.1% | +0.23 [+0.15, +0.31] | +0.14 | +0.00 / -26.1% | - |
| 128 | latency | r8w2 B good sets d=0 | sub | fallback -> MViT-S | +0.00 / +0.0% | +0.00 [+0.00, +0.00] | 0.0% | MViT-S 100% | +0.0% | - | - | - | - |
| 128 | latency | r8w2 B good sets d=0.02 | batch (t=0.7) | routed | -0.86 / +40.0% | -0.19 [-0.75, +0.40] | 70.5% | MNv3-L 71%, MViT-S 29% | +41.8% | +0.23 [-0.10, +0.57] | +0.20 | +1.27 / +26.6% | - |
| 128 | latency | r8w2 B good sets d=0.02 | sub (t=0.99) | forced | -0.10 / -77.6% | +0.00 [-0.17, +0.18] | 13.8% | MViT-S 86%, MNv3-L 9%, R34 3%, EffB0 1% | -75.8% | +0.28 [+0.12, +0.44] | +0.13 | +0.00 / -17.2% | - |
| 128 | latency | r8w2 B good sets d=0.02 | sub | fallback -> MViT-S | +0.00 / +0.0% | +0.00 [+0.00, +0.00] | 0.0% | MViT-S 100% | +0.0% | - | - | - | - |
| 128 | latency | r8w2 B good sets d=0.05 | batch (t=0.92) | routed | -0.70 / +23.6% | -0.15 [-0.67, +0.35] | 51.3% | MNv3-L 51%, MViT-S 49% | +28.9% | +0.16 [-0.22, +0.50] | +0.13 | +0.46 / +16.8% | - |
| 128 | latency | r8w2 B good sets d=0.05 | sub (t=0.99) | forced | -0.56 / -89.4% | -0.35 [-0.79, +0.07] | 54.2% | MViT-S 46%, MNv3-L 41%, R18 7%, EffB0 2%, R34 2%, Shuf 1% | -88.6% | +0.55 [+0.25, +0.83] | +0.25 | +0.58 / +19.0% | - |
| 128 | latency | r8w2 B good sets d=0.05 | sub | fallback -> MViT-S | +0.00 / +0.0% | +0.00 [+0.00, +0.00] | 0.0% | MViT-S 100% | +0.0% | - | - | - | - |
| 128 | latency | tiny A kmeans-acc20 | batch (delta=0.0) | forced | -0.03 / -2.7% | +0.05 [+0.00, +0.15] | 2.6% | MViT-S 97%, MNv3-L 3% | -2.1% | +0.06 [+0.01, +0.17] | +0.06 | +0.00 / -30.5% | - |
| 128 | latency | tiny A kmeans-acc20 | batch | fallback -> MViT-S | +0.00 / +0.0% | +0.00 [+0.00, +0.00] | 0.0% | MViT-S 100% | +0.0% | - | - | - | - |
| 128 | latency | tiny A kmeans-acc20 | sub (delta=0.0) | forced | -0.87 / -36.6% | -0.24 [-0.67, +0.20] | 56.3% | MNv3-L 53%, MViT-S 44%, EffB0 3% | -36.9% | +0.27 [-0.04, +0.59] | +0.08 | +0.67 / +19.7% | - |
| 128 | latency | tiny A kmeans-acc20 | sub | fallback -> MViT-S | +0.00 / +0.0% | +0.00 [+0.00, +0.00] | 0.0% | MViT-S 100% | +0.0% | - | - | - | - |
| 128 | latency | tiny A spectral-conf10 | batch (delta=0.0) | forced | -0.05 / -1.0% | +0.11 [+0.00, +0.27] | 6.4% | MViT-S 94%, MNv3-L 6% | +0.4% | +0.16 [+0.05, +0.30] | +0.15 | +0.00 / -25.4% | - |
| 128 | latency | tiny A spectral-conf10 | batch | fallback -> MViT-S | +0.00 / +0.0% | +0.00 [+0.00, +0.00] | 0.0% | MViT-S 100% | +0.0% | - | - | - | - |
| 128 | latency | tiny A spectral-conf10 | sub (delta=0.005) | routed | -0.54 / +17.1% | -0.04 [-0.53, +0.47] | 54.8% | MNv3-L 55%, MViT-S 45% | +17.0% | +0.43 [+0.07, +0.78] | +0.23 | +0.59 / +19.2% | - |
| 128 | latency | tiny A superclass20 | batch (delta=0.0) | forced | -0.07 / -1.8% | +0.05 [+0.00, +0.13] | 3.8% | MViT-S 96%, MNv3-L 4% | -1.3% | +0.07 [+0.02, +0.15] | +0.07 | +0.00 / -29.3% | - |
| 128 | latency | tiny A superclass20 | batch | fallback -> MViT-S | +0.00 / +0.0% | +0.00 [+0.00, +0.00] | 0.0% | MViT-S 100% | +0.0% | - | - | - | - |
| 128 | latency | tiny A superclass20 | sub (delta=0.005) | forced | -0.70 / -18.2% | -0.19 [-0.66, +0.34] | 60.2% | MNv3-L 57%, MViT-S 40%, R34 3% | -8.4% | +0.34 [-0.01, +0.67] | +0.17 | +0.89 / +22.1% | - |
| 128 | latency | tiny A superclass20 | sub | fallback -> MViT-S | +0.00 / +0.0% | +0.00 [+0.00, +0.00] | 0.0% | MViT-S 100% | +0.0% | - | - | - | - |
| 128 | latency | tiny B good sets d=0 | batch (t=0.56) | routed | -0.97 / +43.1% | -0.42 [-1.03, +0.17] | 75.6% | MNv3-L 76%, MViT-S 24% | +46.8% | -0.03 [-0.35, +0.29] | -0.00 | +1.52 / +28.0% | - |
| 128 | latency | tiny B good sets d=0 | sub (t=0.99) | forced | +0.00 / -17.5% | +0.01 [+0.00, +0.03] | 0.3% | MViT-S 100% | -14.7% | +0.02 [+0.01, +0.04] | +0.02 | +0.00 / -32.6% | - |
| 128 | latency | tiny B good sets d=0 | sub | fallback -> MViT-S | +0.00 / +0.0% | +0.00 [+0.00, +0.00] | 0.0% | MViT-S 100% | +0.0% | - | - | - | - |
| 128 | latency | tiny B good sets d=0.02 | batch (t=0.7) | routed | -0.76 / +34.3% | -0.38 [-0.96, +0.23] | 76.9% | MNv3-L 77%, MViT-S 23% | +47.7% | +0.04 [-0.25, +0.32] | +0.04 | +1.57 / +27.4% | - |
| 128 | latency | tiny B good sets d=0.02 | sub (t=0.99) | forced | +0.04 / -41.9% | +0.06 [+0.00, +0.13] | 1.8% | MViT-S 98%, MNv3-L 1% | -43.0% | +0.10 [+0.04, +0.17] | +0.07 | +0.00 / -31.2% | - |
| 128 | latency | tiny B good sets d=0.02 | sub | fallback -> MViT-S | +0.00 / +0.0% | +0.00 [+0.00, +0.00] | 0.0% | MViT-S 100% | +0.0% | - | - | - | - |
| 128 | latency | tiny B good sets d=0.05 | batch (t=0.92) | routed | -0.43 / +17.0% | -0.19 [-0.64, +0.21] | 33.3% | MViT-S 67%, MNv3-L 33% | +18.5% | -0.00 [-0.35, +0.32] | -0.01 | +0.07 / +0.1% | - |
| 128 | latency | tiny B good sets d=0.05 | sub (t=0.99) | forced | -0.11 / -51.4% | -0.26 [-0.60, +0.10] | 31.2% | MViT-S 69%, MNv3-L 25%, R18 5%, EffB0 2% | -52.8% | +0.21 [-0.10, +0.52] | +0.00 | +0.07 / -1.6% | - |
| 128 | latency | tiny B good sets d=0.05 | sub | fallback -> MViT-S | +0.00 / +0.0% | +0.00 [+0.00, +0.00] | 0.0% | MViT-S 100% | +0.0% | - | - | - | - |
