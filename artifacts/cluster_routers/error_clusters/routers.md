# Error-based clusters, step 2: trained cluster routers on the 9-model bank (PC)

Heads trained on development 8k (15% early-stopping holdout, seed 42); policies locked on router_calibration 2k (cheapest within 1 pp of ResNet101, fixed classifiers and the MNv3-L->R101 cascade family compete, fallback reported as fallback); test 10k is a follow-up comparison after locking (seen before). Savings are PC cost-table predictions vs fixed ResNet101 at the same B, ROUTER COST INCLUDED (timed below); MobileViT-S costs are estimates. vis-* and B targets need no class label at inference; the router predicts them.

SUMMARY

## Summary (latency objective): best lock per B (test gap pp / test saving / family)

Cell: routed lock with the largest calibration saving among the two families; 'fb' = both families fell back to a fixed classifier; '*' = cheaper than the cascade lock on calibration.

| grouping | backbone | B1 | B8 | B16 | B32 | B64 | B128 |
|---|---|---|---|---|---|---|---|
| cascade MNv3-L->R101 | - | -1.27 / +39.0% | fb | fb | fb | +1.70 / +20.5% | +1.60 / +54.9% |
| A-err-bin-km-8 | r8w2 | -1.44 / +34.4% sub | fb | fb | -1.57 / +9.9% batch* | -1.46 / +32.6% batch* | -1.25 / +33.8% batch |
| A-err-bin-km-8 | tiny | -1.39 / +11.6% sub | fb | fb | -1.15 / +3.6% batch* | -0.77 / +17.4% batch | -0.34 / +13.5% batch |
| A-err-bin-hamming-12 | r8w2 | -1.00 / +18.6% sub | fb | fb | -0.96 / +1.5% batch* | -0.82 / +17.6% batch | -0.80 / +20.0% batch |
| A-err-bin-hamming-12 | tiny | -2.18 / +18.2% sub | fb | fb | -1.09 / +2.3% batch* | -0.97 / +16.8% batch | -1.60 / +17.2% sub |
| A-err-bin-pattern | r8w2 | -1.02 / +18.0% sub | fb | fb | -1.50 / +6.3% batch* | -0.92 / +23.0% batch | -0.82 / +21.8% batch |
| A-err-bin-pattern | tiny | -1.29 / +8.3% sub | fb | fb | fb | -0.23 / +4.5% batch | -0.10 / +1.8% batch |
| A-err-soft-km-8 | r8w2 | -1.30 / +19.8% sub | fb | fb | fb | -1.41 / +34.0% batch* | -0.31 / +3.1% batch |
| A-err-soft-km-8 | tiny | -2.02 / +24.7% sub | fb | fb | -1.24 / +5.1% batch* | -0.53 / +14.3% batch | -0.42 / +10.2% batch |
| A-err-rel-km-5 | r8w2 | -1.75 / +34.1% sub | fb | fb | -1.06 / +2.1% batch* | -1.14 / +19.5% batch | -0.95 / +19.7% batch |
| A-err-rel-km-5 | tiny | -1.15 / +9.3% sub | fb | fb | fb | -0.48 / +10.3% batch | -0.10 / +3.9% batch |
| A-err-rel-km-12 | r8w2 | -1.26 / +17.6% sub | fb | fb | fb | -0.51 / +7.6% batch | -0.88 / +29.5% batch |
| A-err-rel-km-12 | tiny | fb | fb | fb | fb | -0.37 / +7.0% batch | -0.13 / +3.0% batch |

## Summary (energy objective): best lock per B (test gap pp / test saving / family)

Cell: routed lock with the largest calibration saving among the two families; 'fb' = both families fell back to a fixed classifier; '*' = cheaper than the cascade lock on calibration.

| grouping | backbone | B1 | B8 | B16 | B32 | B64 | B128 |
|---|---|---|---|---|---|---|---|
| cascade MNv3-L->R101 | - | -1.27 / +55.9% | -1.27 / +27.9% | -1.27 / +16.7% | fb | +0.90 / +35.5% | -1.26 / +60.8% |
| A-err-bin-km-8 | r8w2 | fb | -1.12 / +19.1% batch | -1.07 / +20.4% batch* | -1.57 / +25.3% batch* | -1.46 / +31.4% batch | -1.25 / +31.9% batch |
| A-err-bin-km-8 | tiny | fb | -1.14 / +10.6% batch | -1.24 / +27.4% batch* | -1.15 / +19.2% batch* | -0.77 / +21.2% batch | -0.34 / +14.3% batch |
| A-err-bin-hamming-12 | r8w2 | -1.31 / +7.3% sub | -0.72 / +13.3% batch | -1.37 / +21.0% batch* | -0.96 / +16.8% batch* | -0.82 / +18.0% batch | -0.61 / +27.1% sub |
| A-err-bin-hamming-12 | tiny | fb | -0.75 / +8.0% batch | -1.24 / +23.2% batch* | -1.09 / +17.4% batch* | -0.97 / +20.9% batch | -1.60 / +30.8% sub |
| A-err-bin-pattern | r8w2 | fb | -0.60 / +15.0% batch | -0.62 / +16.9% batch* | -1.50 / +21.8% batch* | -0.92 / +22.8% batch | -0.82 / +19.8% batch |
| A-err-bin-pattern | tiny | fb | -0.73 / +3.6% batch | -0.77 / +20.7% batch* | -1.11 / +12.5% batch* | -0.23 / +9.3% batch | -1.04 / +14.2% sub |
| A-err-soft-km-8 | r8w2 | fb | -0.89 / +17.9% batch | -0.86 / +16.6% batch* | -0.71 / +6.9% batch* | -1.41 / +32.7% batch | -0.85 / +13.7% sub |
| A-err-soft-km-8 | tiny | fb | -1.15 / +11.1% batch | -1.17 / +25.2% batch* | -1.24 / +21.1% batch* | -0.53 / +18.3% batch | -0.42 / +11.2% batch |
| A-err-rel-km-5 | r8w2 | -1.83 / +9.4% sub | -0.71 / +12.5% batch | -0.58 / +15.1% batch* | -1.06 / +17.6% batch* | -1.14 / +19.6% batch | -1.48 / +18.9% sub |
| A-err-rel-km-5 | tiny | fb | -1.18 / +8.2% batch | -0.96 / +22.8% batch* | -1.04 / +15.7% batch* | -0.48 / +14.7% batch | -0.10 / +4.8% batch |
| A-err-rel-km-12 | r8w2 | fb | -0.27 / +6.9% batch | -0.76 / +16.4% batch* | -0.62 / +7.1% batch* | -0.51 / +8.6% batch | -0.88 / +27.6% batch |
| A-err-rel-km-12 | tiny | fb | -0.80 / +5.8% batch | -0.50 / +22.5% batch* | -0.70 / +15.0% batch* | -0.37 / +11.5% batch | -0.13 / +4.0% batch |

## Router first-stage cost (PC, FP16, Executor._first) vs fixed ResNet101

| backbone | B1 ms (% of R101) | B8 ms (% of R101) | B16 ms (% of R101) | B32 ms (% of R101) | B64 ms (% of R101) | B128 ms (% of R101) |
|---|---|---|---|---|---|---|
| r8w2 | 3.57 (14%) | 3.66 (15%) | 3.58 (15%) | 3.60 (12%) | 3.85 (7%) | 3.48 (3%) |
| tiny | 2.72 (11%) | 2.82 (12%) | 2.73 (11%) | 2.77 (9%) | 2.80 (5%) | 2.79 (3%) |

## Group / membership prediction accuracy on router_calibration 2k

A heads: top-1 group accuracy (majority-group rate in brackets). B heads: mean per-model membership accuracy (mean majority rate in brackets).

| grouping | r8w2 | tiny |
|---|---|---|
| A-err-bin-km-8 | 61.4 (60.9) | 60.9 (60.9) |
| A-err-bin-hamming-12 | 75.8 (75.5) | 75.5 (75.5) |
| A-err-bin-pattern | 55.1 (54.8) | 54.8 (54.8) |
| A-err-soft-km-8 | 53.0 (51.4) | 51.3 (51.4) |
| A-err-rel-km-5 | 68.6 (68.5) | 68.5 (68.5) |
| A-err-rel-km-12 | 64.2 (64.2) | 64.2 (64.2) |

## Routed locks in detail (test follow-up)

shuffle = routed minus difficulty-matched shuffle control; random = gap of a random mix of the same choices; cascade = MNv3-L->R101 at the same share leaving R101 (threshold from calibration).

| B | obj | grouping | backbone | family (setting) | cal gap / saving | test gap [95% CI] | leave R101 | models | test saving | shuffle added [CI] | random-mix gap | cascade @ matched: gap / saving | cheaper than cascade lock |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | ene | A-err-bin-hamming-12 | r8w2 | sub (delta=0.045) | -0.85 / +6.7% | -1.31 [-1.89, -0.72] | 74.6% | R18 54%, R101 25%, MNv3-L 16%, MViT-S 3% | +7.3% | +1.99 [+1.53, +2.43] | -3.17 | +0.36 / -41.2% | no |
| 1 | ene | A-err-rel-km-5 | r8w2 | sub (delta=0.05) | -0.85 / +9.2% | -1.83 [-2.45, -1.19] | 78.3% | R18 56%, R101 22%, MNv3-L 20%, MViT-S 2% | +9.4% | +1.54 [+1.09, +1.99] | -3.32 | +0.31 / -46.2% | no |
| 1 | lat | A-err-bin-hamming-12 | r8w2 | sub (delta=0.03) | -0.65 / +17.7% | -1.00 [-1.53, -0.51] | 64.4% | R18 44%, R101 36%, R50 7%, R34 6%, MNv3-L 5%, MViT-S 3% | +18.6% | +1.95 [+1.52, +2.39] | -2.76 | +0.59 / -38.5% | no |
| 1 | lat | A-err-bin-hamming-12 | tiny | sub (delta=0.035) | -0.95 / +17.2% | -2.18 [-2.78, -1.53] | 69.2% | R101 31%, R18 30%, MNv3-L 12%, R50 11%, R34 9%, MViT-S 7% | +18.2% | +0.56 [+0.09, +1.02] | -2.68 | +0.47 / -43.5% | no |
| 1 | lat | A-err-bin-km-8 | r8w2 | sub (delta=0.05) | -0.95 / +33.4% | -1.44 [-2.05, -0.81] | 79.4% | R18 57%, R101 21%, MNv3-L 7%, R50 6%, R34 6%, MViT-S 3% | +34.4% | +2.04 [+1.56, +2.51] | -3.45 | +0.31 / -55.9% | no |
| 1 | lat | A-err-bin-km-8 | tiny | sub (delta=0.03) | -0.70 / +11.8% | -1.39 [-1.94, -0.78] | 63.5% | R101 37%, R18 25%, MNv3-L 11%, R34 9%, R50 9%, MViT-S 8% | +11.6% | +1.05 [+0.61, +1.52] | -2.42 | +0.61 / -37.7% | no |
| 1 | lat | A-err-bin-pattern | r8w2 | sub (delta=0.03) | -0.95 / +18.3% | -1.02 [-1.59, -0.43] | 67.7% | R18 40%, R101 32%, R34 9%, MNv3-L 7%, MViT-S 6%, R50 6% | +18.0% | +1.84 [+1.37, +2.36] | -2.80 | +0.54 / -41.8% | no |
| 1 | lat | A-err-bin-pattern | tiny | sub (delta=0.025) | -1.00 / +8.9% | -1.29 [-1.85, -0.72] | 58.6% | R101 41%, R18 25%, MNv3-L 11%, R50 9%, R34 8%, MViT-S 7% | +8.3% | +0.97 [+0.48, +1.43] | -2.25 | +0.83 / -30.1% | no |
| 1 | lat | A-err-rel-km-12 | r8w2 | sub (delta=0.03) | -1.00 / +18.3% | -1.26 [-1.84, -0.65] | 66.9% | R18 38%, R101 33%, R50 11%, R34 8%, MNv3-L 7%, MViT-S 4% | +17.6% | +1.56 [+1.08, +2.02] | -2.75 | +0.55 / -41.0% | no |
| 1 | lat | A-err-rel-km-5 | r8w2 | sub (delta=0.05) | -0.85 / +33.3% | -1.75 [-2.40, -1.10] | 78.3% | R18 56%, R101 22%, R34 8%, R50 7%, MNv3-L 5%, MViT-S 2% | +34.1% | +1.74 [+1.31, +2.20] | -3.43 | +0.31 / -54.5% | no |
| 1 | lat | A-err-rel-km-5 | tiny | sub (delta=0.025) | -0.90 / +9.9% | -1.15 [-1.69, -0.65] | 54.5% | R101 46%, R18 29%, R34 8%, MNv3-L 8%, R50 8%, MViT-S 2% | +9.3% | +1.12 [+0.70, +1.56] | -2.24 | +0.92 / -25.0% | no |
| 1 | lat | A-err-soft-km-8 | r8w2 | sub (delta=0.03) | -0.85 / +20.1% | -1.30 [-1.83, -0.74] | 68.7% | R18 41%, R101 31%, R50 9%, R34 8%, MNv3-L 7%, MViT-S 5% | +19.8% | +1.66 [+1.21, +2.10] | -2.85 | +0.48 / -42.9% | no |
| 1 | lat | A-err-soft-km-8 | tiny | sub (delta=0.04) | -0.80 / +24.6% | -2.02 [-2.65, -1.35] | 74.9% | R18 36%, R101 25%, R50 11%, MNv3-L 11%, R34 10%, MViT-S 7% | +24.7% | +0.97 [+0.50, +1.45] | -2.97 | +0.34 / -50.6% | no |
| 8 | ene | A-err-bin-hamming-12 | r8w2 | batch (delta=0.025) | -0.87 / +12.6% | -0.72 [-1.21, -0.21] | 48.6% | R101 51%, MNv3-L 39%, MViT-S 6%, R18 4% | +13.3% | +0.84 [+0.41, +1.27] | -1.45 | +1.29 / -54.0% | no |
| 8 | ene | A-err-bin-hamming-12 | tiny | batch (delta=0.025) | -0.76 / +7.4% | -0.75 [-1.27, -0.25] | 47.3% | R101 53%, MNv3-L 34%, MViT-S 13% | +8.0% | +0.58 [+0.16, +1.01] | -1.32 | +1.29 / -54.2% | no |
| 8 | ene | A-err-bin-km-8 | r8w2 | batch (delta=0.025) | -0.99 / +17.0% | -1.12 [-1.65, -0.59] | 56.5% | R101 44%, MNv3-L 42%, MViT-S 7%, R18 7% | +19.1% | +0.69 [+0.28, +1.13] | -1.74 | +0.89 / -52.8% | no |
| 8 | ene | A-err-bin-km-8 | tiny | batch (delta=0.025) | -0.89 / +11.3% | -1.14 [-1.68, -0.58] | 50.0% | R101 50%, MNv3-L 38%, MViT-S 11% | +10.6% | +0.27 [-0.11, +0.71] | -1.41 | +1.25 / -54.1% | no |
| 8 | ene | A-err-bin-pattern | r8w2 | batch (delta=0.025) | -0.91 / +14.0% | -0.60 [-1.12, -0.11] | 51.3% | R101 49%, MNv3-L 40%, MViT-S 7%, R18 4% | +15.0% | +0.95 [+0.53, +1.36] | -1.54 | +1.13 / -53.8% | no |
| 8 | ene | A-err-bin-pattern | tiny | batch (delta=0.02) | -0.77 / +3.1% | -0.73 [-1.17, -0.28] | 39.4% | R101 61%, MNv3-L 29%, MViT-S 10% | +3.6% | +0.38 [-0.04, +0.77] | -1.10 | +1.70 / -52.7% | no |
| 8 | ene | A-err-rel-km-12 | r8w2 | batch (delta=0.02) | -0.78 / +6.9% | -0.27 [-0.77, +0.19] | 39.8% | R101 60%, MNv3-L 30%, MViT-S 6%, R18 3% | +6.9% | +0.88 [+0.49, +1.26] | -1.19 | +1.68 / -52.8% | no |
| 8 | ene | A-err-rel-km-12 | tiny | batch (delta=0.02) | -0.80 / +7.0% | -0.80 [-1.29, -0.31] | 39.5% | R101 60%, MNv3-L 34%, MViT-S 5% | +5.8% | +0.34 [-0.04, +0.73] | -1.13 | +1.70 / -52.8% | no |
| 8 | ene | A-err-rel-km-5 | r8w2 | batch (delta=0.02) | -0.74 / +11.4% | -0.71 [-1.23, -0.21] | 45.7% | R101 54%, MNv3-L 38%, R18 4%, MViT-S 3% | +12.5% | +0.70 [+0.29, +1.10] | -1.40 | +1.38 / -54.2% | no |
| 8 | ene | A-err-rel-km-5 | tiny | batch (delta=0.02) | -0.79 / +6.7% | -1.18 [-1.66, -0.71] | 41.8% | R101 58%, MNv3-L 36%, MViT-S 4%, R18 2% | +8.2% | +0.08 [-0.29, +0.48] | -1.23 | +1.60 / -54.1% | no |
| 8 | ene | A-err-soft-km-8 | r8w2 | batch (delta=0.025) | -1.00 / +17.6% | -0.89 [-1.46, -0.30] | 55.8% | R101 44%, MNv3-L 43%, MViT-S 8%, R18 5% | +17.9% | +0.82 [+0.43, +1.24] | -1.67 | +0.89 / -52.7% | no |
| 8 | ene | A-err-soft-km-8 | tiny | batch (delta=0.025) | -0.81 / +11.0% | -1.15 [-1.69, -0.63] | 48.5% | R101 52%, MNv3-L 40%, MViT-S 8% | +11.1% | +0.29 [-0.12, +0.74] | -1.39 | +1.29 / -53.9% | no |
| 16 | ene | A-err-bin-hamming-12 | r8w2 | batch (delta=0.025) | -0.91 / +19.9% | -1.37 [-1.90, -0.88] | 47.4% | R101 53%, R50 20%, MNv3-L 18%, MViT-S 8% | +21.0% | +0.12 [-0.30, +0.55] | -1.37 | +1.29 / -13.1% | yes |
| 16 | ene | A-err-bin-hamming-12 | tiny | batch (delta=0.025) | -0.59 / +22.0% | -1.24 [-1.76, -0.74] | 45.8% | R101 54%, MNv3-L 21%, MViT-S 16%, R50 9% | +23.2% | +0.07 [-0.35, +0.51] | -1.26 | +1.36 / -13.6% | yes |
| 16 | ene | A-err-bin-km-8 | r8w2 | batch (delta=0.02) | -0.75 / +17.1% | -1.07 [-1.54, -0.63] | 40.6% | R101 59%, MNv3-L 20%, R50 10%, MViT-S 9% | +20.4% | +0.16 [-0.23, +0.60] | -1.16 | +1.67 / -16.1% | yes |
| 16 | ene | A-err-bin-km-8 | tiny | batch (delta=0.025) | -0.94 / +26.8% | -1.24 [-1.76, -0.70] | 47.2% | R101 53%, MNv3-L 32%, MViT-S 10%, R50 6% | +27.4% | +0.11 [-0.32, +0.53] | -1.33 | +1.29 / -13.1% | yes |
| 16 | ene | A-err-bin-pattern | r8w2 | batch (delta=0.02) | -0.57 / +16.1% | -0.62 [-1.09, -0.21] | 30.7% | R101 69%, MNv3-L 16%, R50 8%, MViT-S 7% | +16.9% | +0.27 [-0.14, +0.66] | -0.87 | +1.96 / -18.9% | yes |
| 16 | ene | A-err-bin-pattern | tiny | batch (delta=0.02) | -0.54 / +19.6% | -0.77 [-1.24, -0.27] | 33.6% | R101 66%, MNv3-L 20%, MViT-S 11%, R50 2% | +20.7% | +0.13 [-0.27, +0.50] | -0.93 | +1.95 / -18.4% | yes |
| 16 | ene | A-err-rel-km-12 | r8w2 | batch (delta=0.02) | -0.98 / +18.0% | -0.76 [-1.23, -0.33] | 30.6% | R101 69%, MNv3-L 14%, R50 11%, MViT-S 5% | +16.4% | +0.15 [-0.23, +0.52] | -0.89 | +1.96 / -18.9% | yes |
| 16 | ene | A-err-rel-km-12 | tiny | batch (delta=0.02) | -0.74 / +22.9% | -0.50 [-0.99, -0.03] | 33.9% | R101 66%, MNv3-L 24%, MViT-S 5%, R50 4%, EffB0 2% | +22.5% | +0.45 [+0.02, +0.87] | -0.98 | +1.92 / -18.6% | yes |
| 16 | ene | A-err-rel-km-5 | r8w2 | batch (delta=0.015) | -0.54 / +15.1% | -0.58 [-0.95, -0.18] | 24.6% | R101 75%, MNv3-L 13%, R50 7%, MViT-S 3%, EffB0 1% | +15.1% | +0.14 [-0.22, +0.46] | -0.72 | +1.91 / -21.2% | yes |
| 16 | ene | A-err-rel-km-5 | tiny | batch (delta=0.02) | -0.74 / +22.3% | -0.96 [-1.47, -0.46] | 37.4% | R101 63%, MNv3-L 23%, R50 7%, MViT-S 6%, EffB0 1% | +22.8% | +0.09 [-0.33, +0.49] | -1.07 | +1.78 / -17.4% | yes |
| 16 | ene | A-err-soft-km-8 | r8w2 | batch (delta=0.02) | -0.64 / +17.5% | -0.86 [-1.30, -0.42] | 31.4% | R101 69%, MNv3-L 13%, R50 8%, MViT-S 8%, EffB0 3% | +16.6% | +0.07 [-0.36, +0.46] | -0.90 | +1.94 / -19.1% | yes |
| 16 | ene | A-err-soft-km-8 | tiny | batch (delta=0.025) | -0.97 / +25.9% | -1.17 [-1.68, -0.65] | 43.4% | R101 57%, MNv3-L 24%, MViT-S 8%, R50 8%, EffB0 4% | +25.2% | +0.09 [-0.33, +0.50] | -1.25 | +1.53 / -14.5% | yes |
| 32 | ene | A-err-bin-hamming-12 | r8w2 | batch (delta=0.025) | -0.70 / +16.1% | -0.96 [-1.43, -0.49] | 42.3% | R101 58%, MNv3-L 29%, MViT-S 13% | +16.8% | +0.20 [-0.21, +0.58] | -1.17 | +1.57 / -19.1% | yes |
| 32 | ene | A-err-bin-hamming-12 | tiny | batch (delta=0.025) | -0.63 / +15.4% | -1.09 [-1.60, -0.66] | 44.2% | R101 56%, MViT-S 25%, MNv3-L 20% | +17.4% | +0.03 [-0.36, +0.44] | -1.16 | +1.47 / -21.0% | yes |
| 32 | ene | A-err-bin-km-8 | r8w2 | batch (delta=0.025) | -0.86 / +20.6% | -1.57 [-2.19, -1.01] | 51.9% | R101 48%, MNv3-L 43%, MViT-S 7%, R34 2% | +25.3% | -0.04 [-0.47, +0.40] | -1.51 | +1.09 / -26.2% | yes |
| 32 | ene | A-err-bin-km-8 | tiny | batch (delta=0.025) | -0.79 / +20.8% | -1.15 [-1.66, -0.69] | 41.7% | R101 58%, MNv3-L 27%, MViT-S 15% | +19.2% | -0.01 [-0.39, +0.38] | -1.14 | +1.63 / -18.1% | yes |
| 32 | ene | A-err-bin-pattern | r8w2 | batch (delta=0.025) | -0.87 / +17.6% | -1.50 [-2.04, -0.97] | 47.4% | R101 53%, MNv3-L 39%, MViT-S 9% | +21.8% | -0.14 [-0.56, +0.31] | -1.34 | +1.29 / -23.1% | yes |
| 32 | ene | A-err-bin-pattern | tiny | batch (delta=0.02) | -0.43 / +9.0% | -1.11 [-1.55, -0.67] | 30.1% | R101 70%, MNv3-L 18%, MViT-S 12% | +12.5% | -0.28 [-0.66, +0.08] | -0.82 | +1.93 / -11.8% | yes |
| 32 | ene | A-err-rel-km-12 | r8w2 | batch (delta=0.02) | -0.52 / +8.4% | -0.62 [-1.03, -0.21] | 23.4% | R101 77%, MNv3-L 18%, MViT-S 5% | +7.1% | +0.05 [-0.34, +0.38] | -0.67 | +1.84 / -15.0% | yes |
| 32 | ene | A-err-rel-km-12 | tiny | batch (delta=0.02) | -0.54 / +12.9% | -0.70 [-1.08, -0.35] | 28.5% | R101 71%, MNv3-L 27%, MViT-S 2% | +15.0% | +0.13 [-0.20, +0.48] | -0.83 | +1.98 / -12.1% | yes |
| 32 | ene | A-err-rel-km-5 | r8w2 | batch (delta=0.02) | -0.72 / +16.5% | -1.06 [-1.60, -0.59] | 39.7% | R101 60%, MNv3-L 33%, MViT-S 6% | +17.6% | +0.08 [-0.35, +0.48] | -1.14 | +1.69 / -16.6% | yes |
| 32 | ene | A-err-rel-km-5 | tiny | batch (delta=0.02) | -0.65 / +13.7% | -1.04 [-1.46, -0.64] | 32.1% | R101 68%, MNv3-L 26%, MViT-S 6% | +15.7% | -0.15 [-0.56, +0.21] | -0.91 | +1.91 / -12.2% | yes |
| 32 | ene | A-err-soft-km-8 | r8w2 | batch (delta=0.02) | -0.38 / +6.8% | -0.71 [-1.09, -0.34] | 23.1% | R101 77%, MNv3-L 18%, MViT-S 5% | +6.9% | -0.06 [-0.40, +0.29] | -0.65 | +1.87 / -15.4% | yes |
| 32 | ene | A-err-soft-km-8 | tiny | batch (delta=0.025) | -0.74 / +20.5% | -1.24 [-1.76, -0.79] | 41.0% | R101 59%, MNv3-L 33%, MViT-S 8% | +21.1% | -0.07 [-0.49, +0.33] | -1.16 | +1.65 / -17.6% | yes |
| 32 | lat | A-err-bin-hamming-12 | r8w2 | batch (delta=0.025) | -0.70 / +0.8% | -0.96 [-1.44, -0.52] | 42.3% | R101 58%, MNv3-L 29%, MViT-S 13% | +1.5% | +0.20 [-0.21, +0.60] | -1.17 | +1.57 / -50.0% | yes |
| 32 | lat | A-err-bin-hamming-12 | tiny | batch (delta=0.025) | -0.63 / +0.1% | -1.09 [-1.60, -0.66] | 44.2% | R101 56%, MViT-S 25%, MNv3-L 20% | +2.3% | +0.03 [-0.39, +0.45] | -1.16 | +1.47 / -50.3% | yes |
| 32 | lat | A-err-bin-km-8 | r8w2 | batch (delta=0.025) | -0.86 / +5.3% | -1.57 [-2.20, -0.99] | 51.9% | R101 48%, MNv3-L 43%, MViT-S 7%, R34 2% | +9.9% | -0.04 [-0.46, +0.39] | -1.51 | +1.09 / -50.7% | yes |
| 32 | lat | A-err-bin-km-8 | tiny | batch (delta=0.025) | -0.79 / +5.2% | -1.15 [-1.61, -0.67] | 41.7% | R101 58%, MNv3-L 27%, MViT-S 15% | +3.6% | -0.01 [-0.41, +0.37] | -1.14 | +1.63 / -50.1% | yes |
| 32 | lat | A-err-bin-pattern | r8w2 | batch (delta=0.025) | -0.87 / +2.4% | -1.50 [-2.01, -0.94] | 47.4% | R101 53%, MNv3-L 39%, MViT-S 9% | +6.3% | -0.14 [-0.59, +0.28] | -1.34 | +1.29 / -51.1% | yes |
| 32 | lat | A-err-rel-km-5 | r8w2 | batch (delta=0.02) | -0.72 / +1.1% | -1.06 [-1.57, -0.60] | 39.7% | R101 60%, MNv3-L 33%, MViT-S 6% | +2.1% | +0.08 [-0.31, +0.52] | -1.14 | +1.69 / -49.4% | yes |
| 32 | lat | A-err-soft-km-8 | tiny | batch (delta=0.025) | -0.74 / +4.6% | -1.24 [-1.71, -0.73] | 41.0% | R101 59%, MNv3-L 33%, MViT-S 8% | +5.1% | -0.07 [-0.48, +0.29] | -1.16 | +1.65 / -49.6% | yes |
| 64 | ene | A-err-bin-hamming-12 | r8w2 | batch (delta=0.025) | -0.63 / +16.6% | -0.82 [-1.35, -0.34] | 38.5% | R101 62%, MNv3-L 21%, MViT-S 18% | +18.0% | +0.22 [-0.25, +0.65] | -1.03 | +1.70 / +29.3% | no |
| 64 | ene | A-err-bin-hamming-12 | tiny | batch (delta=0.025) | -0.45 / +19.9% | -0.97 [-1.61, -0.45] | 38.5% | R101 62%, MViT-S 28%, MNv3-L 10% | +20.9% | +0.04 [-0.44, +0.52] | -0.97 | +1.70 / +29.3% | no |
| 64 | ene | A-err-bin-km-8 | r8w2 | batch (delta=0.025) | -0.75 / +22.5% | -1.46 [-1.99, -0.92] | 55.1% | MNv3-L 47%, R101 45%, MViT-S 8% | +31.4% | +0.17 [-0.29, +0.62] | -1.57 | +0.90 / +17.9% | no |
| 64 | ene | A-err-bin-km-8 | tiny | batch (delta=0.025) | -0.54 / +23.2% | -0.77 [-1.22, -0.29] | 35.3% | R101 65%, MNv3-L 18%, MViT-S 17% | +21.2% | +0.17 [-0.27, +0.57] | -0.94 | +1.92 / +30.6% | no |
| 64 | ene | A-err-bin-pattern | r8w2 | batch (delta=0.025) | -0.58 / +17.5% | -0.92 [-1.46, -0.42] | 43.6% | R101 56%, MNv3-L 31%, MViT-S 12% | +22.8% | +0.33 [-0.11, +0.75] | -1.21 | +1.49 / +27.9% | no |
| 64 | ene | A-err-bin-pattern | tiny | batch (delta=0.02) | -0.19 / +9.6% | -0.23 [-0.55, +0.13] | 14.7% | R101 85%, MViT-S 8%, MNv3-L 6% | +9.3% | +0.14 [-0.19, +0.47] | -0.39 | +0.80 / +35.0% | no |
| 64 | ene | A-err-rel-km-12 | r8w2 | batch (delta=0.02) | -0.25 / +6.2% | -0.51 [-0.87, -0.18] | 19.9% | R101 80%, MNv3-L 16%, MViT-S 4% | +8.6% | +0.05 [-0.31, +0.37] | -0.56 | +1.54 / +33.1% | no |
| 64 | ene | A-err-rel-km-12 | tiny | batch (delta=0.02) | -0.28 / +11.5% | -0.37 [-0.71, -0.01] | 15.4% | R101 85%, MNv3-L 15% | +11.5% | +0.06 [-0.26, +0.37] | -0.45 | +0.89 / +35.1% | no |
| 64 | ene | A-err-rel-km-5 | r8w2 | batch (delta=0.02) | -0.46 / +16.8% | -1.14 [-1.69, -0.63] | 38.5% | R101 62%, MNv3-L 28%, MViT-S 11% | +19.6% | -0.07 [-0.55, +0.39] | -1.06 | +1.70 / +29.3% | no |
| 64 | ene | A-err-rel-km-5 | tiny | batch (delta=0.02) | -0.31 / +14.9% | -0.48 [-0.86, -0.13] | 23.1% | R101 77%, MNv3-L 13%, MViT-S 10% | +14.7% | +0.12 [-0.22, +0.46] | -0.62 | +1.87 / +31.6% | no |
| 64 | ene | A-err-soft-km-8 | r8w2 | batch (delta=0.025) | -0.96 / +29.5% | -1.41 [-1.99, -0.84] | 58.3% | MNv3-L 46%, R101 42%, MViT-S 12% | +32.7% | +0.27 [-0.18, +0.72] | -1.64 | +0.83 / +16.0% | no |
| 64 | ene | A-err-soft-km-8 | tiny | batch (delta=0.025) | -0.59 / +20.7% | -0.53 [-0.94, -0.14] | 28.2% | R101 72%, MNv3-L 19%, MViT-S 9% | +18.3% | +0.21 [-0.20, +0.60] | -0.78 | +1.97 / +29.3% | no |
| 64 | lat | A-err-bin-hamming-12 | r8w2 | batch (delta=0.025) | -0.63 / +16.1% | -0.82 [-1.35, -0.31] | 38.5% | R101 62%, MNv3-L 21%, MViT-S 18% | +17.6% | +0.22 [-0.25, +0.64] | -1.03 | +1.70 / +19.8% | no |
| 64 | lat | A-err-bin-hamming-12 | tiny | batch (delta=0.025) | -0.45 / +15.7% | -0.97 [-1.51, -0.44] | 38.5% | R101 62%, MViT-S 28%, MNv3-L 10% | +16.8% | +0.04 [-0.47, +0.47] | -0.97 | +1.70 / +19.8% | no |
| 64 | lat | A-err-bin-km-8 | r8w2 | batch (delta=0.025) | -0.75 / +22.7% | -1.46 [-2.09, -0.93] | 55.1% | MNv3-L 47%, R101 45%, MViT-S 8% | +32.6% | +0.17 [-0.32, +0.68] | -1.57 | +0.90 / +10.5% | yes |
| 64 | lat | A-err-bin-km-8 | tiny | batch (delta=0.025) | -0.54 / +19.5% | -0.77 [-1.21, -0.33] | 35.3% | R101 65%, MNv3-L 18%, MViT-S 17% | +17.4% | +0.17 [-0.27, +0.60] | -0.94 | +1.92 / +19.7% | no |
| 64 | lat | A-err-bin-pattern | r8w2 | batch (delta=0.025) | -0.58 / +17.2% | -0.92 [-1.46, -0.41] | 43.6% | R101 56%, MNv3-L 31%, MViT-S 12% | +23.0% | +0.33 [-0.09, +0.77] | -1.21 | +1.49 / +18.5% | no |
| 64 | lat | A-err-bin-pattern | tiny | batch (delta=0.02) | -0.19 / +4.8% | -0.23 [-0.56, +0.13] | 14.7% | R101 85%, MViT-S 8%, MNv3-L 6% | +4.5% | +0.14 [-0.16, +0.47] | -0.39 | +0.80 / +13.4% | no |
| 64 | lat | A-err-rel-km-12 | r8w2 | batch (delta=0.02) | -0.25 / +4.9% | -0.51 [-0.88, -0.19] | 19.9% | R101 80%, MNv3-L 16%, MViT-S 4% | +7.6% | +0.05 [-0.31, +0.35] | -0.56 | +1.54 / +15.0% | no |
| 64 | lat | A-err-rel-km-12 | tiny | batch (delta=0.02) | -0.28 / +7.1% | -0.37 [-0.72, -0.03] | 15.4% | R101 85%, MNv3-L 15% | +7.0% | +0.06 [-0.28, +0.36] | -0.45 | +0.89 / +13.7% | no |
| 64 | lat | A-err-rel-km-5 | r8w2 | batch (delta=0.02) | -0.46 / +16.4% | -1.14 [-1.75, -0.63] | 38.5% | R101 62%, MNv3-L 28%, MViT-S 11% | +19.5% | -0.07 [-0.59, +0.37] | -1.06 | +1.70 / +19.8% | no |
| 64 | lat | A-err-rel-km-5 | tiny | batch (delta=0.02) | -0.31 / +10.6% | -0.48 [-0.84, -0.11] | 23.1% | R101 77%, MNv3-L 13%, MViT-S 10% | +10.3% | +0.12 [-0.19, +0.49] | -0.62 | +1.87 / +16.5% | no |
| 64 | lat | A-err-soft-km-8 | r8w2 | batch (delta=0.025) | -0.96 / +30.4% | -1.41 [-2.00, -0.85] | 58.3% | MNv3-L 46%, R101 42%, MViT-S 12% | +34.0% | +0.27 [-0.17, +0.69] | -1.64 | +0.83 / +8.2% | yes |
| 64 | lat | A-err-soft-km-8 | tiny | batch (delta=0.025) | -0.59 / +17.0% | -0.53 [-0.94, -0.17] | 28.2% | R101 72%, MNv3-L 19%, MViT-S 9% | +14.3% | +0.21 [-0.16, +0.59] | -0.78 | +1.97 / +16.5% | no |
| 128 | ene | A-err-bin-hamming-12 | r8w2 | batch (delta=0.025) | -0.53 / +13.2% | -0.80 [-1.40, -0.22] | 34.6% | R101 65%, MNv3-L 18%, MViT-S 17% | +17.9% | +0.18 [-0.37, +0.65] | -0.91 | +1.89 / +46.1% | no |
| 128 | ene | A-err-bin-hamming-12 | r8w2 | sub (delta=0.04) | -0.79 / +26.8% | -0.61 [-1.29, +0.12] | 71.5% | MNv3-L 67%, R101 29%, MViT-S 3% | +27.1% | +1.80 [+1.38, +2.23] | -2.05 | +0.43 / +12.8% | no |
| 128 | ene | A-err-bin-hamming-12 | tiny | batch (delta=0.025) | -0.36 / +12.7% | -0.87 [-1.50, -0.37] | 32.1% | R101 68%, MViT-S 26%, MNv3-L 6% | +16.2% | -0.05 [-0.56, +0.40] | -0.79 | +1.90 / +49.6% | no |
| 128 | ene | A-err-bin-hamming-12 | tiny | sub (delta=0.035) | -0.70 / +29.5% | -1.60 [-2.32, -0.91] | 69.2% | MNv3-L 61%, R101 31%, MViT-S 7% | +30.8% | +0.51 [+0.05, +0.99] | -1.99 | +0.47 / +16.7% | no |
| 128 | ene | A-err-bin-km-8 | r8w2 | batch (delta=0.025) | -0.66 / +19.3% | -1.25 [-1.97, -0.57] | 48.7% | R101 51%, MNv3-L 38%, MViT-S 10% | +31.9% | +0.14 [-0.38, +0.71] | -1.36 | +1.29 / +32.5% | no |
| 128 | ene | A-err-bin-km-8 | r8w2 | sub (delta=0.02) | -0.79 / +16.7% | -0.97 [-1.50, -0.41] | 62.5% | R101 38%, MNv3-L 27%, MNv3-S 19%, Shuf 11%, MViT-S 6% | +17.3% | +3.40 [+2.95, +3.79] | -4.35 | +0.65 / +21.8% | no |
| 128 | ene | A-err-bin-km-8 | tiny | batch (delta=0.025) | -0.53 / +18.8% | -0.34 [-0.76, +0.06] | 26.9% | R101 73%, MViT-S 19%, MNv3-L 8% | +14.3% | +0.34 [-0.06, +0.70] | -0.68 | +1.99 / +53.9% | no |
| 128 | ene | A-err-bin-pattern | r8w2 | batch (delta=0.025) | -0.43 / +12.4% | -0.82 [-1.36, -0.35] | 34.6% | R101 65%, MNv3-L 23%, MViT-S 12% | +19.8% | +0.12 [-0.41, +0.58] | -0.94 | +1.89 / +46.1% | no |
| 128 | ene | A-err-bin-pattern | r8w2 | sub (delta=0.02) | -0.63 / +10.3% | -0.65 [-1.22, -0.07] | 58.6% | R101 41%, MNv3-L 35%, Shuf 10%, MNv3-S 7%, MViT-S 7% | +11.1% | +2.40 [+1.96, +2.84] | -2.98 | +0.83 / +22.9% | no |
| 128 | ene | A-err-bin-pattern | tiny | batch (delta=0.02) | -0.03 / +2.4% | -0.10 [-0.25, +0.03] | 7.7% | R101 92%, MViT-S 8% | +2.7% | +0.07 [-0.08, +0.22] | -0.18 | -0.46 / +61.5% | no |
| 128 | ene | A-err-bin-pattern | tiny | sub (delta=0.025) | -0.88 / +13.8% | -1.04 [-1.75, -0.35] | 58.6% | R101 41%, MNv3-L 41%, MViT-S 7%, MNv3-S 6%, Shuf 4% | +14.2% | +1.49 [+0.98, +2.00] | -2.52 | +0.83 / +22.9% | no |
| 128 | ene | A-err-rel-km-12 | r8w2 | batch (delta=0.025) | -0.90 / +27.9% | -0.88 [-1.41, -0.40] | 42.3% | R101 58%, MNv3-L 35%, MViT-S 8% | +27.6% | +0.30 [-0.22, +0.79] | -1.19 | +1.57 / +39.7% | no |
| 128 | ene | A-err-rel-km-12 | r8w2 | sub (delta=0.02) | -0.95 / +2.1% | -0.71 [-1.32, -0.15] | 58.6% | R101 41%, MNv3-L 29%, Shuf 11%, MNv3-S 9%, MViT-S 9% | +1.6% | +2.57 [+2.11, +3.04] | -3.25 | +0.83 / +22.9% | no |
| 128 | ene | A-err-rel-km-12 | tiny | batch (delta=0.02) | -0.12 / +4.4% | -0.13 [-0.33, +0.02] | 6.4% | R101 94%, MNv3-L 5%, MViT-S 1% | +4.0% | +0.05 [-0.17, +0.21] | -0.18 | -0.88 / +61.6% | no |
| 128 | ene | A-err-rel-km-12 | tiny | sub (delta=0.02) | -0.86 / +1.5% | -1.06 [-1.62, -0.48] | 52.8% | R101 47%, MNv3-L 38%, Shuf 6%, MViT-S 5%, MNv3-S 3% | -1.8% | +1.16 [+0.74, +1.59] | -2.16 | +1.02 / +26.3% | no |
| 128 | ene | A-err-rel-km-5 | r8w2 | batch (delta=0.02) | -0.52 / +14.8% | -0.95 [-1.55, -0.39] | 32.1% | R101 68%, MNv3-L 21%, MViT-S 12% | +17.7% | -0.07 [-0.60, +0.39] | -0.87 | +1.90 / +49.6% | no |
| 128 | ene | A-err-rel-km-5 | r8w2 | sub (delta=0.035) | -0.58 / +19.0% | -1.48 [-2.13, -0.85] | 68.0% | MNv3-L 45%, R101 32%, MNv3-S 19%, Shuf 2%, MViT-S 1% | +18.9% | +2.64 [+2.14, +3.13] | -4.04 | +0.52 / +17.5% | no |
| 128 | ene | A-err-rel-km-5 | tiny | batch (delta=0.02) | -0.31 / +9.4% | -0.10 [-0.30, +0.08] | 10.3% | R101 90%, MViT-S 8%, MNv3-L 3% | +4.8% | +0.16 [-0.05, +0.35] | -0.26 | +0.10 / +60.8% | no |
| 128 | ene | A-err-rel-km-5 | tiny | sub (delta=0.01) | -0.58 / +7.9% | -0.61 [-1.18, -0.06] | 38.7% | R101 61%, MNv3-L 32%, MNv3-S 5% | +6.4% | +1.12 [+0.66, +1.59] | -1.69 | +1.69 / +43.0% | no |
| 128 | ene | A-err-soft-km-8 | r8w2 | sub (delta=0.03) | -0.76 / +13.3% | -0.85 [-1.50, -0.19] | 68.7% | MNv3-L 42%, R101 31%, MNv3-S 12%, Shuf 9%, MViT-S 6% | +13.7% | +2.91 [+2.46, +3.37] | -3.66 | +0.48 / +17.4% | no |
| 128 | ene | A-err-soft-km-8 | tiny | batch (delta=0.025) | -0.41 / +15.7% | -0.42 [-0.83, -0.05] | 17.9% | R101 82%, MNv3-L 10%, MViT-S 8% | +11.2% | +0.06 [-0.37, +0.39] | -0.48 | +1.20 / +59.0% | no |
| 128 | lat | A-err-bin-hamming-12 | r8w2 | batch (delta=0.025) | -0.53 / +15.3% | -0.80 [-1.41, -0.27] | 34.6% | R101 65%, MNv3-L 18%, MViT-S 17% | +20.0% | +0.18 [-0.35, +0.65] | -0.91 | +1.89 / +43.7% | no |
| 128 | lat | A-err-bin-hamming-12 | r8w2 | sub (delta=0.04) | -0.79 / +14.9% | -0.61 [-1.21, +0.11] | 71.5% | MNv3-L 67%, R101 29%, MViT-S 3% | +15.8% | +1.80 [+1.40, +2.24] | -2.05 | +0.43 / +10.5% | no |
| 128 | lat | A-err-bin-hamming-12 | tiny | batch (delta=0.025) | -0.36 / +11.8% | -0.87 [-1.42, -0.36] | 32.1% | R101 68%, MViT-S 26%, MNv3-L 6% | +15.4% | -0.05 [-0.56, +0.40] | -0.79 | +1.90 / +46.3% | no |
| 128 | lat | A-err-bin-hamming-12 | tiny | sub (delta=0.035) | -0.70 / +16.1% | -1.60 [-2.37, -0.94] | 69.2% | MNv3-L 61%, R101 31%, MViT-S 7% | +17.2% | +0.51 [+0.04, +0.98] | -1.99 | +0.47 / +12.4% | no |
| 128 | lat | A-err-bin-km-8 | r8w2 | batch (delta=0.025) | -0.66 / +21.3% | -1.25 [-1.98, -0.56] | 48.7% | R101 51%, MNv3-L 38%, MViT-S 10% | +33.8% | +0.14 [-0.40, +0.74] | -1.36 | +1.29 / +32.2% | no |
| 128 | lat | A-err-bin-km-8 | tiny | batch (delta=0.025) | -0.53 / +17.9% | -0.34 [-0.78, +0.06] | 26.9% | R101 73%, MViT-S 19%, MNv3-L 8% | +13.5% | +0.34 [-0.04, +0.72] | -0.68 | +1.99 / +51.3% | no |
| 128 | lat | A-err-bin-pattern | r8w2 | batch (delta=0.025) | -0.43 / +14.4% | -0.82 [-1.44, -0.30] | 34.6% | R101 65%, MNv3-L 23%, MViT-S 12% | +21.8% | +0.12 [-0.39, +0.59] | -0.94 | +1.89 / +43.7% | no |
| 128 | lat | A-err-bin-pattern | tiny | batch (delta=0.02) | -0.03 / +1.4% | -0.10 [-0.26, +0.03] | 7.7% | R101 92%, MViT-S 8% | +1.8% | +0.07 [-0.08, +0.22] | -0.18 | -0.46 / +52.0% | no |
| 128 | lat | A-err-rel-km-12 | r8w2 | batch (delta=0.025) | -0.90 / +29.8% | -0.88 [-1.39, -0.40] | 42.3% | R101 58%, MNv3-L 35%, MViT-S 8% | +29.5% | +0.30 [-0.27, +0.80] | -1.19 | +1.57 / +37.5% | no |
| 128 | lat | A-err-rel-km-12 | tiny | batch (delta=0.02) | -0.12 / +3.4% | -0.13 [-0.33, +0.01] | 6.4% | R101 94%, MNv3-L 5%, MViT-S 1% | +3.0% | +0.05 [-0.16, +0.20] | -0.18 | -0.88 / +51.1% | no |
| 128 | lat | A-err-rel-km-5 | r8w2 | batch (delta=0.02) | -0.52 / +16.9% | -0.95 [-1.61, -0.39] | 32.1% | R101 68%, MNv3-L 21%, MViT-S 12% | +19.7% | -0.07 [-0.63, +0.46] | -0.87 | +1.90 / +46.3% | no |
| 128 | lat | A-err-rel-km-5 | tiny | batch (delta=0.02) | -0.31 / +8.5% | -0.10 [-0.31, +0.07] | 10.3% | R101 90%, MViT-S 8%, MNv3-L 3% | +3.9% | +0.16 [-0.07, +0.36] | -0.26 | +0.10 / +53.4% | no |
| 128 | lat | A-err-soft-km-8 | r8w2 | batch (delta=0.02) | -0.08 / +0.9% | -0.31 [-0.65, -0.05] | 9.0% | R101 91%, MViT-S 5%, MNv3-L 4% | +3.1% | -0.08 [-0.40, +0.18] | -0.23 | -0.22 / +52.9% | no |
| 128 | lat | A-err-soft-km-8 | tiny | batch (delta=0.025) | -0.41 / +14.8% | -0.42 [-0.84, -0.08] | 17.9% | R101 82%, MNv3-L 10%, MViT-S 8% | +10.2% | +0.06 [-0.34, +0.41] | -0.48 | +1.20 / +55.0% | no |

Routed locks: 115 of 264 (grouping x backbone x family x B x objective); the rest fell back to a fixed classifier. Forced arms (cheapest routed setting in budget, evaluated although a fixed model won) are in routers/test/test_rows.json.
