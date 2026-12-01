# Cluster routers v2, step 2: trained group routers on the 9-model bank (PC)

Heads trained on development 8k (15% early-stopping holdout, seed 42); policies locked on router_calibration 2k (cheapest within 1 pp of ResNet101, fixed classifiers and the MNv3-L->R101 cascade family compete, fallback reported as fallback); test 10k is a follow-up comparison after locking (seen before). Savings are PC cost-table predictions vs fixed ResNet101 at the same B, ROUTER COST INCLUDED (timed below); MobileViT-S costs are estimates. vis-* and B targets need no class label at inference; the router predicts them.

## Short summary

- **Scope.** 12 groupings (A: semantic3, semantic7, superclass20, vis-r18in-5, vis-r18in-10, vis-hand-10; B: class / stable good sets, d = 0 / 0.02 / 0.05) x 5 backbones (ResNet8x2, TinyCNN pre40k, MNv3-S cut after timm blocks[1] = tv features[3], cut after blocks[2] = tv features[6], full MNv3-S), per image (sub) and one model per request (batch). 1332 locks; 371 routed, the rest fell back to fixed ResNet101.
- **Group prediction (calibration 2k).** The CIFAR-trained ResNet8x2 predicts semantic groups much better than the truncated MNv3-S (semantic7 88.2% vs 63.8% / 70.2%; superclass20 69.3% vs 31.8% / 42.1%), and is also cheaper on the PC (3.6 ms vs 4.0 / 7.8 ms per request; small-batch latency is launch-bound). The truncated MNv3-S is best only for the colour/texture clusters (vis-hand-10 78.8% vs 60.4%). The full MNv3-S is the best group predictor (semantic7 89.3%) but costs 16 ms, 58-71% of ResNet101 at B1-B32, so it mostly falls back even though its own answers are reused.
- **Per image (B1).** Routed locks miss the budget on test (gaps of about -1.5 to -2.0 pp). The cascade lock is at -1.27 pp and saves 39% latency / 56% energy.
- **One model per request.** The routed locks that stay within 1 pp on test and save more than the cascade lock are all at B16 (energy) or B32 (latency and energy). At those B the cascade lock falls back, or saves less, because splitting each batch costs it -12% to -50%. Best cases:
  - B16 energy: TinyCNN B-class-d0.0, -0.86 pp [-1.33, -0.39], +21.6%, versus +16.7% for the cascade lock.
  - B32 energy: TinyCNN semantic7, -0.97 pp [-1.47, -0.44], +19.7%, versus a cascade fallback.
  - B32 latency: TinyCNN semantic7, +4.1%.
  These savings come mostly from sending whole requests to MNv3-L / MobileViT-S / EffB0, and MobileViT-S costs are estimates. Every CI lower bound goes past -1 pp.
- **Information from the grouping.** Across all 370 routed locks that send images away from R101 on test, the lift over a random mix of the same choices is +0.12 pp on average (median +0.08; sub +0.41, batch +0.07). The difficulty-matched shuffle control gives the same +0.11 pp, and its CI excludes 0 in only 51/370 locks. The routers decide how much to send away; they barely decide which requests.
- **Versus the cascade.** At the same share leaving R101, the MNv3-L->R101 cascade is 2.25 pp more accurate on average (better in 355 of 370). No routed lock beats it on both accuracy and cost. At B64/B128 the cascade lock (+20% / +55% latency, test gap +1.7 / +1.6 pp) dominates every group router (at most about +20-36%, with gaps of -0.4 to -2.0 pp).
- **Verdict (development screening plus a test follow-up; the test set was seen before).** With router cost included, classifier-independent group routers do not give a routing win over the cascade or over random mixing. Their only niche is one-model-per-request routing at B16-B32, where the per-image cascade cannot split batches cheaply. There they act as a sharing rule for whole requests, not as an informed router.

## Summary (latency objective): best lock per B (test gap pp / test saving / family)

Cell: routed lock with the largest calibration saving among the two families; 'fb' = both families fell back to a fixed classifier; '*' = cheaper than the cascade lock on calibration.

| grouping | backbone | B1 | B8 | B16 | B32 | B64 | B128 |
|---|---|---|---|---|---|---|---|
| cascade MNv3-L->R101 | - | -1.27 / +39.0% | fb | fb | fb | +1.70 / +20.5% | +1.60 / +54.9% |
| A-semantic3 | r8w2 | fb | fb | fb | fb | -0.48 / +9.4% batch | +0.00 / +7.1% batch |
| A-semantic3 | tiny | fb | fb | fb | fb | -0.86 / +12.5% batch | -0.16 / +11.3% batch |
| A-semantic3 | mnv3s-b1 | fb | fb | fb | fb | -0.52 / +4.0% batch | -0.03 / -0.2% batch |
| A-semantic3 | mnv3s-b2 | fb | fb | fb | fb | -0.35 / -0.0% batch | -0.03 / -2.6% batch |
| A-semantic3 | mnv3s-full | fb | fb | fb | fb | fb | fb |
| A-semantic7 | r8w2 | -1.82 / +1.3% sub | fb | fb | -1.27 / +1.9% batch* | -0.91 / +17.5% batch* | -0.76 / +13.6% batch |
| A-semantic7 | tiny | -1.84 / +10.0% sub | fb | fb | -0.97 / +4.1% batch* | -0.72 / +17.9% batch | -0.69 / +16.9% batch |
| A-semantic7 | mnv3s-b1 | fb | fb | fb | fb | -0.68 / +12.3% batch | -0.69 / +8.5% batch |
| A-semantic7 | mnv3s-b2 | fb | fb | fb | fb | -0.70 / +7.3% batch | -0.70 / +5.5% batch |
| A-semantic7 | mnv3s-full | fb | fb | fb | fb | fb | -1.15 / +9.4% batch |
| A-superclass20 | r8w2 | fb | fb | fb | -1.32 / +4.8% batch* | -1.20 / +19.8% batch* | -0.90 / +23.4% batch |
| A-superclass20 | tiny | fb | fb | fb | fb | -0.80 / +19.2% batch* | -0.52 / +17.8% batch |
| A-superclass20 | mnv3s-b1 | fb | fb | fb | fb | -0.54 / +11.8% batch | -0.82 / +11.6% batch |
| A-superclass20 | mnv3s-b2 | fb | fb | fb | fb | -0.85 / +9.0% batch | -0.80 / +7.3% batch |
| A-superclass20 | mnv3s-full | fb | fb | fb | fb | fb | -1.09 / +10.8% batch |
| A-vis-r18in-5 | r8w2 | fb | fb | fb | fb | -0.88 / +12.0% batch | -0.66 / +11.5% batch |
| A-vis-r18in-5 | tiny | -2.04 / +9.5% sub | fb | fb | fb | -0.59 / +12.4% batch | -0.48 / +11.8% batch |
| A-vis-r18in-5 | mnv3s-b1 | -1.94 / +3.3% sub | fb | fb | fb | -0.35 / +3.9% batch | -0.24 / +2.7% batch |
| A-vis-r18in-5 | mnv3s-b2 | fb | fb | fb | fb | -0.49 / +2.2% batch | -0.51 / +2.2% batch |
| A-vis-r18in-5 | mnv3s-full | fb | fb | fb | fb | fb | fb |
| A-vis-r18in-10 | r8w2 | fb | fb | fb | -1.23 / +3.5% batch* | -0.94 / +18.3% batch* | -1.07 / +21.9% batch |
| A-vis-r18in-10 | tiny | -1.53 / +4.9% sub | fb | fb | -1.04 / +1.7% batch* | -0.48 / +14.4% batch | -0.77 / +14.9% batch |
| A-vis-r18in-10 | mnv3s-b1 | fb | fb | fb | fb | -0.47 / +8.7% batch | -1.00 / +12.0% batch |
| A-vis-r18in-10 | mnv3s-b2 | fb | fb | fb | fb | -0.39 / +5.8% batch | -0.84 / +7.3% batch |
| A-vis-r18in-10 | mnv3s-full | fb | fb | fb | fb | fb | -1.94 / +14.0% sub |
| A-vis-hand-10 | r8w2 | fb | fb | fb | -1.20 / -0.3% batch* | -1.12 / +16.0% batch | -1.05 / +14.1% batch |
| A-vis-hand-10 | tiny | -1.71 / +1.7% sub | fb | fb | fb | fb | -0.99 / +19.9% batch |
| A-vis-hand-10 | mnv3s-b1 | fb | fb | fb | fb | -1.15 / +16.7% batch* | -0.73 / +16.4% batch |
| A-vis-hand-10 | mnv3s-b2 | fb | fb | fb | fb | fb | -0.98 / +12.7% batch |
| A-vis-hand-10 | mnv3s-full | fb | fb | fb | fb | fb | -0.82 / +6.5% batch |
| B-class-d0.0 | r8w2 | -1.65 / +5.9% sub | fb | fb | -1.25 / +3.0% batch* | -0.93 / +17.5% batch | -0.76 / +26.8% batch |
| B-class-d0.0 | tiny | fb | fb | fb | -1.12 / +1.4% batch* | -1.02 / +13.4% batch | -0.72 / +22.0% batch |
| B-class-d0.0 | mnv3s-b1 | fb | fb | fb | -1.05 / +0.7% batch* | -1.11 / +15.8% batch | -0.40 / +11.0% batch |
| B-class-d0.0 | mnv3s-b2 | fb | fb | fb | fb | -1.21 / +8.6% batch | -0.80 / +14.2% batch |
| B-class-d0.0 | mnv3s-full | fb | fb | fb | fb | fb | -0.66 / +10.8% batch |
| B-stable-d0.0 | r8w2 | fb | fb | fb | fb | -0.31 / +0.3% batch | -0.11 / -0.1% batch |
| B-stable-d0.0 | tiny | fb | fb | fb | fb | fb | fb |
| B-stable-d0.0 | mnv3s-b1 | fb | fb | fb | fb | fb | fb |
| B-stable-d0.0 | mnv3s-b2 | fb | fb | fb | fb | fb | fb |
| B-stable-d0.0 | mnv3s-full | fb | fb | fb | fb | fb | fb |
| B-class-d0.02 | r8w2 | -0.97 / +1.8% sub | fb | fb | -1.02 / -2.0% batch* | -0.84 / +15.1% batch* | -0.36 / +12.3% batch |
| B-class-d0.02 | tiny | fb | fb | fb | -0.89 / +1.6% batch* | -0.73 / +14.2% batch | -0.96 / +25.2% batch |
| B-class-d0.02 | mnv3s-b1 | fb | fb | fb | fb | -0.64 / +8.8% batch | -0.58 / +17.6% batch |
| B-class-d0.02 | mnv3s-b2 | -2.42 / +2.0% sub | fb | fb | fb | -1.22 / +16.1% batch | -0.66 / +13.8% batch |
| B-class-d0.02 | mnv3s-full | fb | fb | fb | fb | fb | -0.62 / +8.7% batch |
| B-stable-d0.02 | r8w2 | fb | fb | fb | fb | -0.31 / +0.3% batch | -0.11 / -0.1% batch |
| B-stable-d0.02 | tiny | fb | fb | fb | fb | fb | fb |
| B-stable-d0.02 | mnv3s-b1 | fb | fb | fb | fb | fb | fb |
| B-stable-d0.02 | mnv3s-b2 | fb | fb | fb | fb | fb | fb |
| B-stable-d0.02 | mnv3s-full | fb | fb | fb | fb | fb | fb |
| B-class-d0.05 | r8w2 | -0.69 / +3.6% sub | fb | fb | -1.16 / +0.3% batch* | -1.09 / +20.0% batch* | -1.15 / +25.4% batch |
| B-class-d0.05 | tiny | fb | fb | fb | -0.83 / +0.2% batch* | -1.08 / +23.8% batch* | -1.37 / +25.6% batch |
| B-class-d0.05 | mnv3s-b1 | fb | fb | fb | -1.64 / -1.1% batch* | -1.29 / +21.1% batch* | -0.60 / +8.7% batch |
| B-class-d0.05 | mnv3s-b2 | fb | fb | fb | fb | -1.03 / +8.4% batch | -1.12 / +11.1% batch |
| B-class-d0.05 | mnv3s-full | fb | fb | fb | fb | -1.16 / +3.0% batch | -1.15 / +18.8% batch |
| B-stable-d0.05 | r8w2 | -1.22 / +1.5% sub | fb | fb | -1.36 / +2.4% batch* | -1.52 / +23.5% batch* | -1.99 / +35.6% batch |
| B-stable-d0.05 | tiny | -1.38 / +7.7% sub | fb | fb | -1.07 / +5.3% batch* | -1.49 / +28.0% batch* | -1.89 / +31.3% batch |
| B-stable-d0.05 | mnv3s-b1 | fb | fb | fb | -1.42 / -1.1% batch* | -1.58 / +23.3% batch* | -1.77 / +29.5% batch |
| B-stable-d0.05 | mnv3s-b2 | fb | fb | fb | fb | -1.45 / +11.2% batch | -1.42 / +15.3% batch |
| B-stable-d0.05 | mnv3s-full | fb | fb | fb | fb | -1.30 / -0.5% batch | -1.29 / +15.0% batch |

## Summary (energy objective): best lock per B (test gap pp / test saving / family)

Cell: routed lock with the largest calibration saving among the two families; 'fb' = both families fell back to a fixed classifier; '*' = cheaper than the cascade lock on calibration.

| grouping | backbone | B1 | B8 | B16 | B32 | B64 | B128 |
|---|---|---|---|---|---|---|---|
| cascade MNv3-L->R101 | - | -1.27 / +55.9% | -1.27 / +27.9% | -1.27 / +16.7% | fb | +0.90 / +35.5% | -1.26 / +60.8% |
| A-semantic3 | r8w2 | fb | fb | -1.37 / +12.8% batch | -0.73 / +4.2% batch* | -0.48 / +10.9% batch | +0.00 / +4.9% batch |
| A-semantic3 | tiny | fb | fb | -1.47 / +14.8% batch* | -0.84 / +9.0% batch* | -0.86 / +17.2% batch | -0.16 / +12.1% batch |
| A-semantic3 | mnv3s-b1 | fb | fb | -1.19 / +10.1% batch | -0.61 / +0.3% batch* | -0.52 / +3.5% batch | -0.03 / -2.8% batch |
| A-semantic3 | mnv3s-b2 | fb | fb | -1.22 / -0.2% batch | fb | -0.35 / +2.4% batch | fb |
| A-semantic3 | mnv3s-full | fb | fb | fb | fb | fb | fb |
| A-semantic7 | r8w2 | fb | -0.92 / +10.0% batch | -0.70 / +13.0% batch | -1.27 / +17.1% batch* | -0.91 / +17.9% batch | -0.76 / +11.5% batch |
| A-semantic7 | tiny | fb | -0.97 / +8.6% batch | -1.33 / +25.9% batch* | -0.97 / +19.7% batch* | -0.72 / +21.8% batch | -0.69 / +17.9% batch |
| A-semantic7 | mnv3s-b1 | fb | -0.93 / +3.2% batch | -1.31 / +22.0% batch* | -0.97 / +9.9% batch* | -0.68 / +11.0% batch | -0.69 / +5.9% batch |
| A-semantic7 | mnv3s-b2 | fb | fb | -1.09 / +11.0% batch | -0.96 / +3.0% batch* | -0.70 / +8.8% batch | -1.85 / +5.5% sub |
| A-semantic7 | mnv3s-full | fb | fb | fb | fb | -0.90 / +9.4% batch | -1.15 / +3.4% batch |
| A-superclass20 | r8w2 | fb | -1.10 / +12.9% batch | -0.86 / +15.9% batch* | -1.32 / +20.0% batch* | -1.20 / +19.9% batch | -0.90 / +21.4% batch |
| A-superclass20 | tiny | fb | -1.06 / +9.1% batch | -1.72 / +27.3% batch* | -0.43 / +2.3% batch* | -0.80 / +22.8% batch | -0.52 / +18.7% batch |
| A-superclass20 | mnv3s-b1 | fb | -0.75 / +4.5% batch | -1.60 / +22.6% batch* | -1.13 / +11.5% batch* | -0.54 / +10.5% batch | -0.82 / +8.9% batch |
| A-superclass20 | mnv3s-b2 | fb | fb | -0.47 / +0.5% batch | -1.11 / +5.7% batch* | -0.85 / +10.2% batch | -0.80 / +2.5% batch |
| A-superclass20 | mnv3s-full | fb | fb | fb | fb | -0.85 / +8.5% batch | -1.09 / +4.8% batch |
| A-vis-r18in-5 | r8w2 | fb | -0.97 / +4.9% batch | -1.05 / +19.9% batch* | -0.89 / +8.8% batch* | -0.88 / +13.2% batch | -1.08 / +13.3% sub |
| A-vis-r18in-5 | tiny | fb | -1.00 / +2.8% batch | -1.09 / +21.0% batch* | -1.07 / +10.9% batch* | -0.59 / +17.1% batch | -0.48 / +12.6% batch |
| A-vis-r18in-5 | mnv3s-b1 | fb | fb | -0.92 / +13.8% batch | -0.74 / +1.5% batch* | -0.35 / +3.3% batch | -1.11 / +5.4% sub |
| A-vis-r18in-5 | mnv3s-b2 | fb | fb | -1.13 / +5.8% batch | fb | -0.49 / +4.4% batch | fb |
| A-vis-r18in-5 | mnv3s-full | fb | fb | fb | fb | fb | fb |
| A-vis-r18in-10 | r8w2 | fb | -1.19 / +12.2% batch | -0.47 / +11.3% batch | -1.23 / +18.3% batch* | -0.94 / +18.8% batch | -1.20 / +23.7% sub |
| A-vis-r18in-10 | tiny | fb | fb | -0.27 / +11.9% batch | -1.04 / +17.1% batch* | -0.48 / +18.6% batch | -1.18 / +26.1% sub |
| A-vis-r18in-10 | mnv3s-b1 | fb | -1.07 / +2.8% batch | -1.22 / +19.7% batch* | -0.96 / +9.7% batch* | -0.47 / +7.6% batch | -1.00 / +9.3% batch |
| A-vis-r18in-10 | mnv3s-b2 | fb | fb | fb | -1.16 / +4.1% batch* | -0.39 / +7.5% batch | -0.84 / +2.4% batch |
| A-vis-r18in-10 | mnv3s-full | fb | fb | -1.48 / -0.7% batch | fb | -0.82 / +5.2% batch | -1.94 / +16.9% sub |
| A-vis-hand-10 | r8w2 | fb | -1.01 / +6.3% batch | -1.31 / +22.1% batch* | -1.20 / +14.5% batch* | -1.12 / +16.8% batch | -1.05 / +11.9% batch |
| A-vis-hand-10 | tiny | fb | fb | -1.72 / +26.7% batch* | fb | -0.89 / +8.3% sub | -0.99 / +20.7% batch |
| A-vis-hand-10 | mnv3s-b1 | fb | fb | -1.77 / +25.0% batch* | fb | -1.15 / +15.0% batch | -0.62 / +19.8% sub |
| A-vis-hand-10 | mnv3s-b2 | fb | fb | -1.66 / +13.3% batch | fb | fb | -0.98 / +7.8% batch |
| A-vis-hand-10 | mnv3s-full | fb | fb | fb | fb | -1.42 / +5.5% batch | -0.82 / +0.4% batch |
| B-class-d0.0 | r8w2 | fb | -0.91 / +5.8% batch | -1.25 / +21.2% batch* | -1.27 / +15.6% batch* | -0.93 / +17.8% batch | -0.76 / +24.6% batch |
| B-class-d0.0 | tiny | fb | -0.75 / +7.3% batch | -0.86 / +21.6% batch* | -1.12 / +15.6% batch* | -1.02 / +17.6% batch | -0.72 / +22.7% batch |
| B-class-d0.0 | mnv3s-b1 | fb | -0.91 / +3.6% batch | -1.15 / +19.2% batch* | -1.04 / +13.4% batch* | -1.11 / +14.3% batch | -0.40 / +8.3% batch |
| B-class-d0.0 | mnv3s-b2 | fb | fb | -1.16 / +9.2% batch | fb | -1.21 / +10.1% batch | -0.80 / +9.1% batch |
| B-class-d0.0 | mnv3s-full | fb | fb | fb | fb | -0.58 / +2.5% batch | -0.66 / +4.7% batch |
| B-stable-d0.0 | r8w2 | fb | -1.05 / +8.1% batch | -0.95 / +18.4% batch* | -0.74 / +3.6% batch* | -0.31 / +2.2% batch | fb |
| B-stable-d0.0 | tiny | fb | -0.42 / -0.7% batch | -0.51 / +16.4% batch* | -0.41 / +1.3% batch* | -0.39 / +5.6% batch | fb |
| B-stable-d0.0 | mnv3s-b1 | fb | fb | -0.25 / +7.7% batch | fb | fb | fb |
| B-stable-d0.0 | mnv3s-b2 | fb | fb | -0.34 / +0.6% batch | fb | fb | fb |
| B-stable-d0.0 | mnv3s-full | fb | fb | fb | fb | fb | fb |
| B-class-d0.02 | r8w2 | fb | -0.80 / +2.8% batch | -0.99 / +18.8% batch* | -1.02 / +12.2% batch* | -0.84 / +15.6% batch | -0.36 / +10.2% batch |
| B-class-d0.02 | tiny | fb | -0.81 / +5.6% batch | -1.02 / +21.8% batch* | -0.89 / +17.1% batch* | -0.73 / +18.3% batch | -0.96 / +26.0% batch |
| B-class-d0.02 | mnv3s-b1 | fb | -0.60 / +2.5% batch | -0.80 / +18.0% batch* | -0.88 / +7.2% batch* | -0.64 / +7.4% batch | -0.58 / +15.1% batch |
| B-class-d0.02 | mnv3s-b2 | fb | fb | -1.44 / +10.2% batch | -1.40 / +10.8% batch* | -1.22 / +16.6% batch | -0.66 / +9.1% batch |
| B-class-d0.02 | mnv3s-full | fb | fb | fb | fb | -1.05 / +10.5% batch | -0.62 / +2.8% batch |
| B-stable-d0.02 | r8w2 | fb | -1.05 / +8.1% batch | -0.95 / +18.4% batch* | -0.74 / +3.6% batch* | -0.31 / +2.2% batch | fb |
| B-stable-d0.02 | tiny | fb | -0.42 / -0.7% batch | -0.51 / +16.4% batch* | -0.41 / +1.3% batch* | -0.39 / +5.6% batch | fb |
| B-stable-d0.02 | mnv3s-b1 | fb | fb | -0.25 / +7.7% batch | fb | fb | fb |
| B-stable-d0.02 | mnv3s-b2 | fb | fb | -0.34 / +0.6% batch | fb | fb | fb |
| B-stable-d0.02 | mnv3s-full | fb | fb | fb | fb | fb | fb |
| B-class-d0.05 | r8w2 | fb | -1.13 / +5.2% batch | -1.24 / +21.4% batch* | -1.16 / +14.6% batch* | -1.09 / +20.5% batch | -1.15 / +23.3% batch |
| B-class-d0.05 | tiny | fb | -1.14 / +5.4% batch | -0.87 / +20.8% batch* | -0.83 / +15.2% batch* | -1.08 / +27.5% batch | -1.37 / +26.4% batch |
| B-class-d0.05 | mnv3s-b1 | fb | -1.00 / -1.7% batch | -0.66 / +15.3% batch* | -1.64 / +12.1% batch* | -1.29 / +19.6% batch | -0.60 / +6.0% batch |
| B-class-d0.05 | mnv3s-b2 | fb | fb | -1.26 / +9.6% batch | -1.01 / +1.9% batch* | -1.03 / +10.2% batch | -1.12 / +6.1% batch |
| B-class-d0.05 | mnv3s-full | fb | fb | fb | fb | -1.16 / +14.6% batch | -1.15 / +12.7% batch |
| B-stable-d0.05 | r8w2 | fb | -0.89 / +5.2% batch | -1.15 / +19.7% batch* | -1.36 / +16.4% batch* | -1.52 / +23.9% batch | -1.99 / +33.4% batch |
| B-stable-d0.05 | tiny | fb | -1.05 / +3.1% batch | -1.14 / +22.6% batch* | -1.07 / +19.9% batch* | -1.49 / +31.4% batch | -1.89 / +32.0% batch |
| B-stable-d0.05 | mnv3s-b1 | fb | fb | -0.94 / +13.1% batch | -1.42 / +11.8% batch* | -1.58 / +21.8% batch | -1.77 / +26.6% batch |
| B-stable-d0.05 | mnv3s-b2 | fb | fb | -1.53 / +8.9% batch | -1.35 / +2.9% batch* | -1.45 / +12.9% batch | -1.42 / +10.3% batch |
| B-stable-d0.05 | mnv3s-full | fb | fb | fb | fb | -1.30 / +11.5% batch | -1.29 / +8.9% batch |

## Router first-stage cost (PC, FP16, Executor._first) vs fixed ResNet101

| backbone | B1 ms (% of R101) | B8 ms (% of R101) | B16 ms (% of R101) | B32 ms (% of R101) | B64 ms (% of R101) | B128 ms (% of R101) |
|---|---|---|---|---|---|---|
| r8w2 | 3.57 (14%) | 3.66 (15%) | 3.58 (15%) | 3.60 (12%) | 3.85 (7%) | 3.48 (3%) |
| tiny | 2.72 (11%) | 2.82 (12%) | 2.73 (11%) | 2.77 (9%) | 2.80 (5%) | 2.79 (3%) |
| mnv3s-b1 | 3.96 (16%) | 4.11 (17%) | 3.92 (16%) | 4.09 (14%) | 3.94 (7%) | 4.26 (4%) |
| mnv3s-b2 | 7.77 (31%) | 7.81 (32%) | 9.34 (39%) | 8.51 (29%) | 7.43 (14%) | 9.58 (10%) |
| mnv3s-full | 16.27 (65%) | 15.97 (65%) | 16.92 (71%) | 17.15 (58%) | 16.95 (31%) | 15.46 (15%) |

## Group / membership prediction accuracy on router_calibration 2k

A heads: top-1 group accuracy (majority-group rate in brackets). B heads: mean per-model membership accuracy (mean majority rate in brackets).

| grouping | r8w2 | tiny | mnv3s-b1 | mnv3s-b2 | mnv3s-full |
|---|---|---|---|---|---|
| A-semantic3 | 92.0 (65.0) | 85.2 (65.0) | 77.8 (65.0) | 81.3 (65.0) | 93.1 (65.0) |
| A-semantic7 | 88.2 (45.0) | 74.4 (45.0) | 63.8 (45.0) | 70.2 (45.0) | 89.3 (45.0) |
| A-superclass20 | 69.3 (5.0) | 49.6 (5.0) | 31.8 (5.0) | 42.1 (5.0) | 74.1 (5.0) |
| A-vis-r18in-5 | 73.9 (26.9) | 64.0 (26.9) | 55.0 (26.9) | 61.7 (26.9) | 72.5 (26.9) |
| A-vis-r18in-10 | 69.0 (17.3) | 57.6 (17.3) | 46.4 (17.3) | 54.3 (17.3) | 69.2 (17.3) |
| A-vis-hand-10 | 60.4 (16.9) | 72.9 (16.9) | 78.8 (16.9) | 76.8 (16.9) | 64.7 (16.9) |
| B-class-d0.0 | 83.6 (74.2) | 78.7 (74.2) | 76.2 (74.2) | 77.5 (74.2) | 85.9 (74.2) |
| B-stable-d0.0 | 88.0 (82.1) | 84.4 (82.1) | 83.2 (82.1) | 83.6 (82.1) | 89.5 (82.1) |
| B-class-d0.02 | 81.4 (68.8) | 74.8 (68.8) | 72.0 (68.8) | 73.5 (68.8) | 84.3 (68.8) |
| B-stable-d0.02 | 88.0 (82.1) | 84.4 (82.1) | 83.2 (82.1) | 83.6 (82.1) | 89.5 (82.1) |
| B-class-d0.05 | 77.6 (63.3) | 69.9 (63.3) | 65.0 (63.3) | 68.1 (63.3) | 80.5 (63.3) |
| B-stable-d0.05 | 79.0 (63.1) | 71.3 (63.1) | 67.8 (63.1) | 69.7 (63.1) | 81.6 (63.1) |

## Routed locks in detail (test follow-up)

shuffle = routed minus difficulty-matched shuffle control; random = gap of a random mix of the same choices; cascade = MNv3-L->R101 at the same share leaving R101 (threshold from calibration).

| B | obj | grouping | backbone | family (setting) | cal gap / saving | test gap [95% CI] | leave R101 | models | test saving | shuffle added [CI] | random-mix gap | cascade @ matched: gap / saving | cheaper than cascade lock |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | lat | A-semantic7 | r8w2 | sub (delta=0.035) | -1.00 / +2.3% | -1.82 [-2.42, -1.24] | 55.9% | R101 44%, R18 20%, R34 13%, R50 9%, MViT-S 9%, MNv3-L 5% | +1.3% | +0.28 [-0.18, +0.74] | -2.15 | +0.88 / -26.8% | no |
| 1 | lat | A-semantic7 | tiny | sub (delta=0.035) | -1.00 / +9.6% | -1.84 [-2.53, -1.20] | 70.7% | R101 29%, MViT-S 20%, R18 19%, R50 13%, MNv3-L 10%, R34 8% | +10.0% | +0.56 [+0.10, +1.03] | -2.44 | +0.43 / -45.3% | no |
| 1 | lat | A-vis-hand-10 | tiny | sub (delta=0.03) | -0.90 / +1.9% | -1.71 [-2.24, -1.15] | 54.5% | R101 46%, R50 17%, R18 14%, MNv3-L 11%, R34 7%, MViT-S 6% | +1.7% | +0.27 [-0.19, +0.71] | -1.94 | +0.92 / -25.0% | no |
| 1 | lat | A-vis-r18in-10 | tiny | sub (delta=0.03) | -1.00 / +5.3% | -1.53 [-2.10, -0.97] | 60.5% | R101 40%, R50 15%, R18 15%, MNv3-L 13%, MViT-S 9%, R34 9% | +4.9% | +0.57 [+0.10, +1.03] | -2.13 | +0.73 / -33.3% | no |
| 1 | lat | A-vis-r18in-5 | mnv3s-b1 | sub (delta=0.03) | -0.70 / +2.7% | -1.94 [-2.61, -1.27] | 81.2% | MNv3-L 30%, R50 25%, MViT-S 20%, R101 19%, R34 6% | +3.3% | +0.43 [-0.00, +0.91] | -2.37 | +0.30 / -57.6% | no |
| 1 | lat | A-vis-r18in-5 | tiny | sub (delta=0.03) | -0.95 / +9.8% | -2.04 [-2.69, -1.39] | 80.1% | R50 28%, R101 20%, MViT-S 19%, MNv3-L 18%, R34 15% | +9.5% | +0.44 [-0.04, +0.89] | -2.47 | +0.31 / -56.6% | no |
| 1 | lat | B-class-d0.0 | r8w2 | sub (t=0.34) | -0.90 / +6.3% | -1.65 [-2.30, -1.05] | 56.1% | R101 44%, R18 28%, R50 8%, R34 8%, MNv3-L 6%, EffB0 4%, MViT-S 2% | +5.9% | +0.69 [+0.24, +1.15] | -2.33 | +0.88 / -27.1% | no |
| 1 | lat | B-class-d0.02 | mnv3s-b2 | sub (t=0.36) | -0.80 / +1.3% | -2.42 [-3.10, -1.72] | 71.2% | R18 35%, R101 29%, R34 13%, MNv3-L 10%, R50 7%, MViT-S 4%, EffB0 2% | +2.0% | +0.47 [-0.01, +0.92] | -2.89 | +0.43 / -46.0% | no |
| 1 | lat | B-class-d0.02 | r8w2 | sub (t=0.54) | -1.00 / +3.0% | -0.97 [-1.52, -0.39] | 53.1% | R101 47%, R18 24%, R34 10%, MNv3-L 8%, R50 5%, MViT-S 3%, EffB0 3% | +1.8% | +1.18 [+0.73, +1.62] | -2.16 | +0.99 / -23.2% | no |
| 1 | lat | B-class-d0.05 | r8w2 | sub (t=0.86) | -1.00 / +3.7% | -0.69 [-1.23, -0.19] | 53.9% | R101 46%, R18 28%, R34 8%, R50 6%, MNv3-L 6%, MViT-S 5%, EffB0 2% | +3.6% | +1.52 [+1.04, +1.96] | -2.19 | +0.95 / -24.0% | no |
| 1 | lat | B-stable-d0.05 | r8w2 | sub (t=0.67) | -0.95 / +1.6% | -1.22 [-1.80, -0.68] | 57.0% | R101 43%, R18 19%, R34 14%, MNv3-L 9%, MViT-S 7%, R50 6%, EffB0 2% | +1.5% | +1.02 [+0.54, +1.49] | -2.21 | +0.85 / -28.7% | no |
| 1 | lat | B-stable-d0.05 | tiny | sub (t=0.54) | -0.90 / +6.9% | -1.38 [-1.98, -0.73] | 64.2% | R101 36%, R18 18%, MNv3-L 14%, R34 12%, MViT-S 11%, R50 7%, EffB0 2% | +7.7% | +0.94 [+0.47, +1.38] | -2.33 | +0.59 / -38.5% | no |
| 8 | ene | A-semantic7 | mnv3s-b1 | batch (delta=0.025) | -0.78 / +2.0% | -0.93 [-1.48, -0.35] | 44.7% | R101 55%, MNv3-L 32%, MViT-S 13% | +3.2% | +0.31 [-0.10, +0.75] | -1.23 | +1.41 / -54.1% | no |
| 8 | ene | A-semantic7 | r8w2 | batch (delta=0.025) | -0.68 / +11.2% | -0.92 [-1.49, -0.35] | 47.7% | R101 52%, MNv3-L 36%, MViT-S 11% | +10.0% | +0.37 [-0.08, +0.79] | -1.35 | +1.29 / -54.2% | no |
| 8 | ene | A-semantic7 | tiny | batch (delta=0.025) | -0.65 / +7.0% | -0.97 [-1.50, -0.46] | 46.7% | R101 53%, MNv3-L 36%, MViT-S 10% | +8.6% | +0.31 [-0.10, +0.75] | -1.31 | +1.30 / -54.4% | no |
| 8 | ene | A-superclass20 | mnv3s-b1 | batch (delta=0.025) | -0.78 / +3.0% | -0.75 [-1.27, -0.22] | 45.8% | R101 54%, MNv3-L 34%, MViT-S 12% | +4.5% | +0.54 [+0.13, +0.93] | -1.27 | +1.36 / -54.1% | no |
| 8 | ene | A-superclass20 | r8w2 | batch (delta=0.025) | -0.97 / +14.5% | -1.10 [-1.63, -0.54] | 51.1% | R101 49%, MNv3-L 40%, MViT-S 10% | +12.9% | +0.33 [-0.09, +0.72] | -1.45 | +1.17 / -53.8% | no |
| 8 | ene | A-superclass20 | tiny | batch (delta=0.025) | -0.78 / +9.6% | -1.06 [-1.60, -0.50] | 46.6% | R101 53%, MNv3-L 36%, MViT-S 10% | +9.1% | +0.25 [-0.14, +0.68] | -1.32 | +1.31 / -54.3% | no |
| 8 | ene | A-vis-hand-10 | r8w2 | batch (delta=0.025) | -0.96 / +7.7% | -1.01 [-1.51, -0.55] | 42.8% | R101 57%, MNv3-L 31%, MViT-S 11% | +6.3% | +0.19 [-0.21, +0.61] | -1.19 | +1.56 / -54.0% | no |
| 8 | ene | A-vis-r18in-10 | mnv3s-b1 | batch (delta=0.025) | -0.81 / +3.0% | -1.07 [-1.61, -0.57] | 45.4% | R101 55%, MNv3-L 30%, MViT-S 15% | +2.8% | +0.20 [-0.22, +0.62] | -1.24 | +1.38 / -54.1% | no |
| 8 | ene | A-vis-r18in-10 | r8w2 | batch (delta=0.025) | -0.75 / +13.0% | -1.19 [-1.72, -0.60] | 53.0% | R101 47%, MNv3-L 38%, MViT-S 15% | +12.2% | +0.27 [-0.18, +0.69] | -1.47 | +0.99 / -53.1% | no |
| 8 | ene | A-vis-r18in-5 | r8w2 | batch (delta=0.025) | -0.98 / +5.5% | -0.97 [-1.52, -0.44] | 46.6% | R101 53%, MNv3-L 25%, MViT-S 22% | +4.9% | +0.27 [-0.18, +0.66] | -1.24 | +1.31 / -54.3% | no |
| 8 | ene | A-vis-r18in-5 | tiny | batch (delta=0.025) | -0.93 / +3.2% | -1.00 [-1.57, -0.48] | 44.7% | R101 55%, MNv3-L 24%, MViT-S 21% | +2.8% | +0.18 [-0.26, +0.61] | -1.19 | +1.41 / -54.1% | no |
| 8 | ene | B-class-d0.0 | mnv3s-b1 | batch (t=0.37) | -0.94 / +4.2% | -0.91 [-1.43, -0.41] | 43.5% | R101 56%, MNv3-L 27%, EffB0 12%, MViT-S 3% | +3.6% | +0.42 [-0.02, +0.80] | -1.33 | +1.49 / -53.6% | no |
| 8 | ene | B-class-d0.0 | r8w2 | batch (t=0.41) | -0.91 / +6.5% | -0.91 [-1.36, -0.44] | 37.6% | R101 62%, MNv3-L 20%, R18 7%, EffB0 7%, MViT-S 2%, R50 2% | +5.8% | +0.39 [-0.00, +0.77] | -1.25 | +1.76 / -52.1% | no |
| 8 | ene | B-class-d0.0 | tiny | batch (t=0.38) | -0.79 / +7.0% | -0.75 [-1.25, -0.25] | 42.7% | R101 57%, MNv3-L 27%, EffB0 10%, R18 3%, MViT-S 2% | +7.3% | +0.59 [+0.17, +0.97] | -1.34 | +1.56 / -54.0% | no |
| 8 | ene | B-class-d0.02 | mnv3s-b1 | batch (t=0.44) | -0.81 / +2.3% | -0.60 [-1.11, -0.07] | 41.5% | R101 58%, MNv3-L 29%, MViT-S 7%, EffB0 4%, R18 1% | +2.5% | +0.62 [+0.20, +1.03] | -1.21 | +1.65 / -54.0% | no |
| 8 | ene | B-class-d0.02 | r8w2 | batch (t=0.5) | -0.94 / +4.7% | -0.80 [-1.33, -0.34] | 35.0% | R101 65%, MNv3-L 19%, MViT-S 6%, R18 4%, EffB0 4%, R50 2% | +2.8% | +0.34 [-0.04, +0.75] | -1.10 | +1.92 / -51.3% | no |
| 8 | ene | B-class-d0.02 | tiny | batch (t=0.45) | -0.91 / +5.6% | -0.81 [-1.30, -0.28] | 41.1% | R101 59%, MNv3-L 25%, MViT-S 7%, EffB0 4%, R18 4%, R50 1% | +5.6% | +0.44 [+0.03, +0.82] | -1.25 | +1.64 / -53.6% | no |
| 8 | ene | B-class-d0.05 | mnv3s-b1 | batch (t=0.69) | -0.94 / +0.1% | -1.00 [-1.53, -0.45] | 46.2% | R101 54%, MViT-S 28%, MNv3-L 18% | -1.7% | +0.21 [-0.24, +0.63] | -1.21 | +1.37 / -54.1% | no |
| 8 | ene | B-class-d0.05 | r8w2 | batch (t=0.73) | -0.99 / +6.1% | -1.13 [-1.62, -0.64] | 41.1% | R101 59%, MNv3-L 17%, MViT-S 12%, R18 6%, EffB0 3%, R34 2%, R50 1% | +5.2% | +0.18 [-0.20, +0.61] | -1.28 | +1.64 / -53.6% | no |
| 8 | ene | B-class-d0.05 | tiny | batch (t=0.7) | -0.99 / +4.4% | -1.14 [-1.67, -0.63] | 43.6% | R101 56%, MNv3-L 26%, MViT-S 14%, R18 2% | +5.4% | +0.12 [-0.32, +0.55] | -1.25 | +1.49 / -53.7% | no |
| 8 | ene | B-stable-d0.0 | r8w2 | batch (t=0.3) | -0.94 / +7.0% | -1.05 [-1.61, -0.54] | 45.7% | R101 54%, MNv3-L 21%, MViT-S 9%, EffB0 8%, R18 4%, R34 2%, R50 2% | +8.1% | +0.40 [-0.01, +0.82] | -1.44 | +1.38 / -54.2% | no |
| 8 | ene | B-stable-d0.0 | tiny | batch (t=0.3) | -0.81 / +0.7% | -0.42 [-0.84, +0.01] | 34.5% | R101 66%, MNv3-L 15%, MViT-S 9%, EffB0 7%, R18 2%, R34 1% | -0.7% | +0.65 [+0.26, +1.07] | -1.04 | +1.90 / -51.0% | no |
| 8 | ene | B-stable-d0.02 | r8w2 | batch (t=0.3) | -0.94 / +7.0% | -1.05 [-1.62, -0.49] | 45.7% | R101 54%, MNv3-L 21%, MViT-S 9%, EffB0 8%, R18 4%, R34 2%, R50 2% | +8.1% | +0.40 [-0.04, +0.80] | -1.44 | +1.38 / -54.2% | no |
| 8 | ene | B-stable-d0.02 | tiny | batch (t=0.3) | -0.81 / +0.7% | -0.42 [-0.83, +0.03] | 34.5% | R101 66%, MNv3-L 15%, MViT-S 9%, EffB0 7%, R18 2%, R34 1% | -0.7% | +0.65 [+0.27, +1.02] | -1.04 | +1.90 / -51.0% | no |
| 8 | ene | B-stable-d0.05 | r8w2 | batch (t=0.58) | -0.99 / +6.4% | -0.89 [-1.37, -0.39] | 44.6% | R101 55%, MNv3-L 21%, MViT-S 16%, R34 2%, EffB0 2%, R50 2%, R18 2% | +5.2% | +0.44 [+0.02, +0.84] | -1.28 | +1.45 / -54.1% | no |
| 8 | ene | B-stable-d0.05 | tiny | batch (t=0.57) | -0.95 / +2.0% | -1.05 [-1.59, -0.49] | 43.4% | R101 57%, MNv3-L 24%, MViT-S 18% | +3.1% | +0.15 [-0.30, +0.56] | -1.18 | +1.53 / -53.7% | no |
| 16 | ene | A-semantic3 | mnv3s-b1 | batch (delta=0.025) | -0.56 / +11.4% | -1.19 [-1.70, -0.72] | 32.6% | R101 67%, MViT-S 33% | +10.1% | -0.43 [-0.83, -0.03] | -0.77 | +1.91 / -19.2% | no |
| 16 | ene | A-semantic3 | mnv3s-b2 | batch (delta=0.025) | -0.70 / +1.0% | -1.22 [-1.75, -0.73] | 35.4% | R101 65%, MViT-S 35% | -0.2% | -0.40 [-0.79, +0.01] | -0.84 | +1.93 / -18.0% | no |
| 16 | ene | A-semantic3 | r8w2 | batch (delta=0.025) | -0.77 / +12.9% | -1.37 [-1.93, -0.82] | 42.2% | R101 58%, MViT-S 42% | +12.8% | -0.40 [-0.83, +0.00] | -1.00 | +1.57 / -15.0% | no |
| 16 | ene | A-semantic3 | tiny | batch (delta=0.025) | -0.73 / +15.5% | -1.47 [-2.01, -0.95] | 41.6% | R101 58%, MViT-S 42% | +14.8% | -0.53 [-0.95, -0.14] | -0.99 | +1.63 / -15.3% | yes |
| 16 | ene | A-semantic7 | mnv3s-b1 | batch (delta=0.025) | -0.79 / +20.0% | -1.31 [-1.85, -0.75] | 44.5% | R101 56%, MNv3-L 27%, MViT-S 16% | +22.0% | -0.14 [-0.58, +0.29] | -1.21 | +1.45 / -14.0% | yes |
| 16 | ene | A-semantic7 | mnv3s-b2 | batch (delta=0.025) | -0.96 / +10.6% | -1.09 [-1.59, -0.53] | 42.2% | R101 58%, MNv3-L 27%, MViT-S 12%, R50 3% | +11.0% | +0.05 [-0.38, +0.48] | -1.18 | +1.57 / -15.0% | no |
| 16 | ene | A-semantic7 | r8w2 | batch (delta=0.02) | -0.47 / +14.3% | -0.70 [-1.08, -0.35] | 18.6% | R101 81%, MNv3-L 11%, MViT-S 6% | +13.0% | -0.20 [-0.57, +0.10] | -0.52 | +1.29 / -18.3% | no |
| 16 | ene | A-semantic7 | tiny | batch (delta=0.025) | -0.88 / +25.0% | -1.33 [-1.90, -0.82] | 45.3% | R101 55%, MNv3-L 28%, MViT-S 13%, R50 3%, EffB0 2% | +25.9% | -0.06 [-0.48, +0.36] | -1.26 | +1.40 / -13.6% | yes |
| 16 | ene | A-superclass20 | mnv3s-b1 | batch (delta=0.025) | -0.94 / +21.1% | -1.60 [-2.18, -0.96] | 46.1% | R101 54%, MNv3-L 28%, MViT-S 17%, R50 1% | +22.6% | -0.36 [-0.80, +0.09] | -1.26 | +1.38 / -13.4% | yes |
| 16 | ene | A-superclass20 | mnv3s-b2 | batch (delta=0.02) | -0.41 / +0.4% | -0.47 [-0.87, -0.10] | 16.8% | R101 83%, MNv3-L 11%, MViT-S 6% | +0.5% | -0.04 [-0.39, +0.32] | -0.46 | +1.01 / -17.4% | no |
| 16 | ene | A-superclass20 | r8w2 | batch (delta=0.02) | -0.72 / +16.5% | -0.86 [-1.24, -0.49] | 24.8% | R101 75%, MNv3-L 16%, MViT-S 6%, EffB0 1% | +15.9% | -0.18 [-0.57, +0.18] | -0.70 | +1.92 / -20.9% | yes |
| 16 | ene | A-superclass20 | tiny | batch (delta=0.025) | -0.98 / +26.4% | -1.72 [-2.29, -1.20] | 46.4% | R101 54%, MNv3-L 30%, MViT-S 10%, R50 4%, EffB0 2% | +27.3% | -0.40 [-0.87, +0.05] | -1.32 | +1.34 / -13.5% | yes |
| 16 | ene | A-vis-hand-10 | mnv3s-b1 | batch (delta=0.025) | -0.97 / +24.1% | -1.77 [-2.32, -1.24] | 46.2% | R101 54%, MNv3-L 33%, MViT-S 10%, EffB0 1%, R50 1% | +25.0% | -0.48 [-0.90, -0.09] | -1.30 | +1.37 / -13.4% | yes |
| 16 | ene | A-vis-hand-10 | mnv3s-b2 | batch (delta=0.025) | -0.98 / +14.3% | -1.66 [-2.22, -1.12] | 43.8% | R101 56%, MNv3-L 32%, MViT-S 9%, EffB0 2%, R50 1% | +13.3% | -0.42 [-0.84, +0.01] | -1.24 | +1.48 / -14.3% | no |
| 16 | ene | A-vis-hand-10 | r8w2 | batch (delta=0.025) | -0.83 / +22.9% | -1.31 [-1.78, -0.81] | 42.7% | R101 57%, MNv3-L 24%, MViT-S 16%, EffB0 2% | +22.1% | -0.15 [-0.54, +0.26] | -1.17 | +1.56 / -15.0% | yes |
| 16 | ene | A-vis-hand-10 | tiny | batch (delta=0.025) | -0.91 / +27.6% | -1.72 [-2.25, -1.18] | 44.0% | R101 56%, MNv3-L 30%, MViT-S 11%, EffB0 2%, R50 1% | +26.7% | -0.49 [-0.91, -0.07] | -1.24 | +1.48 / -14.3% | yes |
| 16 | ene | A-vis-r18in-10 | mnv3s-b1 | batch (delta=0.025) | -0.91 / +20.7% | -1.22 [-1.70, -0.67] | 41.1% | R101 59%, MNv3-L 22%, MViT-S 18% | +19.7% | -0.13 [-0.58, +0.33] | -1.10 | +1.64 / -15.7% | yes |
| 16 | ene | A-vis-r18in-10 | mnv3s-full | batch (delta=0.025) | -0.91 / +0.6% | -1.48 [-2.03, -0.96] | 47.5% | R101 52%, MNv3-L 28%, MViT-S 15%, R50 2%, EffB0 2% | -0.7% | -0.14 [-0.58, +0.31] | -1.32 | +1.29 / -13.0% | no |
| 16 | ene | A-vis-r18in-10 | r8w2 | batch (delta=0.02) | -0.34 / +12.4% | -0.47 [-0.83, -0.11] | 17.1% | R101 83%, MViT-S 9%, MNv3-L 8% | +11.3% | -0.01 [-0.36, +0.31] | -0.45 | +1.06 / -17.6% | no |
| 16 | ene | A-vis-r18in-10 | tiny | batch (delta=0.02) | -0.20 / +12.3% | -0.27 [-0.56, +0.02] | 13.9% | R101 86%, MViT-S 8%, MNv3-L 5% | +11.9% | +0.08 [-0.20, +0.35] | -0.36 | +0.69 / -13.6% | no |
| 16 | ene | A-vis-r18in-5 | mnv3s-b1 | batch (delta=0.025) | -0.44 / +14.0% | -0.92 [-1.42, -0.41] | 35.7% | R101 64%, MViT-S 27%, MNv3-L 9% | +13.8% | -0.06 [-0.48, +0.35] | -0.89 | +1.93 / -18.1% | no |
| 16 | ene | A-vis-r18in-5 | mnv3s-b2 | batch (delta=0.025) | -0.69 / +5.2% | -1.13 [-1.64, -0.63] | 41.1% | R101 59%, MViT-S 27%, MNv3-L 14% | +5.8% | -0.12 [-0.51, +0.32] | -1.05 | +1.64 / -15.7% | no |
| 16 | ene | A-vis-r18in-5 | r8w2 | batch (delta=0.025) | -0.78 / +20.1% | -1.05 [-1.60, -0.52] | 43.2% | R101 57%, MViT-S 24%, MNv3-L 19% | +19.9% | +0.07 [-0.33, +0.50] | -1.13 | +1.54 / -14.7% | yes |
| 16 | ene | A-vis-r18in-5 | tiny | batch (delta=0.025) | -0.59 / +21.1% | -1.09 [-1.63, -0.52] | 43.8% | R101 56%, MViT-S 28%, MNv3-L 16% | +21.0% | +0.05 [-0.38, +0.50] | -1.13 | +1.48 / -14.3% | yes |
| 16 | ene | B-class-d0.0 | mnv3s-b1 | batch (t=0.37) | -0.99 / +18.9% | -1.15 [-1.66, -0.67] | 36.3% | R101 64%, EffB0 20%, R50 9%, MNv3-L 5%, MViT-S 3% | +19.2% | +0.00 [-0.44, +0.43] | -1.16 | +1.86 / -17.8% | yes |
| 16 | ene | B-class-d0.0 | mnv3s-b1 | sub (t=0.94) | +0.05 / +3.9% | +0.00 [+0.00, +0.00] | 0.0% | R101 100% | +4.1% | +0.00 [+0.00, +0.00] | +0.00 | -2.89 / +58.8% | no |
| 16 | ene | B-class-d0.0 | mnv3s-b2 | batch (t=0.37) | -0.91 / +10.3% | -1.16 [-1.67, -0.67] | 37.3% | R101 63%, EffB0 24%, R50 9%, MNv3-L 2%, MViT-S 1% | +9.2% | +0.07 [-0.37, +0.52] | -1.22 | +1.78 / -17.4% | no |
| 16 | ene | B-class-d0.0 | r8w2 | batch (t=0.39) | -0.95 / +20.8% | -1.25 [-1.70, -0.81] | 38.7% | R101 61%, EffB0 18%, R50 12%, MNv3-L 5%, R18 2%, MViT-S 2% | +21.2% | +0.00 [-0.42, +0.39] | -1.27 | +1.69 / -16.7% | yes |
| 16 | ene | B-class-d0.0 | tiny | batch (t=0.38) | -0.95 / +22.3% | -0.86 [-1.33, -0.39] | 34.6% | R101 65%, EffB0 20%, R50 9%, MNv3-L 2%, MViT-S 2% | +21.6% | +0.25 [-0.17, +0.65] | -1.13 | +1.89 / -18.0% | yes |
| 16 | ene | B-class-d0.0 | tiny | sub (t=0.99) | +0.00 / +7.1% | +0.00 [+0.00, +0.00] | 0.0% | R101 100% | +7.2% | +0.00 [+0.00, +0.00] | -0.00 | -2.85 / +58.4% | no |
| 16 | ene | B-class-d0.02 | mnv3s-b1 | batch (t=0.44) | -0.73 / +18.1% | -0.80 [-1.27, -0.32] | 30.2% | R101 70%, MNv3-L 13%, EffB0 11%, MViT-S 5%, R50 2% | +18.0% | +0.10 [-0.30, +0.47] | -0.91 | +1.93 / -19.2% | yes |
| 16 | ene | B-class-d0.02 | mnv3s-b1 | sub (t=0.95) | +0.00 / +3.7% | +0.00 [+0.00, +0.00] | 0.0% | R101 100% | +4.1% | +0.00 [+0.00, +0.00] | +0.00 | -2.85 / +58.4% | no |
| 16 | ene | B-class-d0.02 | mnv3s-b2 | batch (t=0.43) | -0.90 / +10.4% | -1.44 [-1.97, -0.91] | 43.7% | R101 56%, EffB0 12%, MNv3-L 11%, MViT-S 10%, R50 9%, R18 1% | +10.2% | -0.17 [-0.61, +0.29] | -1.32 | +1.49 / -14.5% | no |
| 16 | ene | B-class-d0.02 | r8w2 | batch (t=0.47) | -0.84 / +21.7% | -0.99 [-1.44, -0.52] | 34.6% | R101 65%, MNv3-L 10%, R50 8%, EffB0 8%, MViT-S 6%, R18 2% | +18.8% | +0.06 [-0.36, +0.47] | -1.07 | +1.89 / -18.0% | yes |
| 16 | ene | B-class-d0.02 | tiny | batch (t=0.44) | -1.00 / +22.6% | -1.02 [-1.54, -0.52] | 38.7% | R101 61%, EffB0 11%, MViT-S 10%, MNv3-L 8%, R50 8%, R18 1% | +21.8% | +0.12 [-0.32, +0.56] | -1.17 | +1.69 / -16.7% | yes |
| 16 | ene | B-class-d0.02 | tiny | sub (t=0.99) | +0.00 / +6.7% | +0.00 [-0.05, +0.06] | 0.3% | R101 100% | +5.2% | +0.01 [-0.05, +0.07] | +0.00 | -2.63 / +54.0% | no |
| 16 | ene | B-class-d0.05 | mnv3s-b1 | batch (t=0.69) | -0.92 / +17.0% | -0.66 [-1.13, -0.15] | 41.6% | R101 58%, MViT-S 32%, MNv3-L 10% | +15.3% | +0.38 [-0.03, +0.79] | -1.04 | +1.63 / -15.3% | yes |
| 16 | ene | B-class-d0.05 | mnv3s-b1 | sub (t=0.97) | +0.00 / +4.3% | +0.01 [+0.00, +0.03] | 0.1% | R101 100% | +3.8% | +0.01 [+0.00, +0.04] | -0.00 | -2.81 / +57.0% | no |
| 16 | ene | B-class-d0.05 | mnv3s-b2 | batch (t=0.69) | -0.97 / +11.2% | -1.26 [-1.86, -0.71] | 48.5% | R101 52%, MViT-S 26%, MNv3-L 16%, EffB0 3%, R50 2% | +9.6% | +0.04 [-0.43, +0.46] | -1.32 | +1.29 / -12.8% | no |
| 16 | ene | B-class-d0.05 | r8w2 | batch (t=0.7) | -0.94 / +22.0% | -1.24 [-1.79, -0.74] | 45.0% | R101 55%, MViT-S 17%, MNv3-L 15%, R50 5%, EffB0 4%, R34 2%, R18 2% | +21.4% | +0.09 [-0.35, +0.51] | -1.31 | +1.42 / -13.7% | yes |
| 16 | ene | B-class-d0.05 | tiny | batch (t=0.7) | -0.86 / +20.2% | -0.87 [-1.38, -0.38] | 38.9% | R101 61%, MViT-S 20%, MNv3-L 15%, EffB0 3% | +20.8% | +0.14 [-0.24, +0.55] | -1.05 | +1.68 / -16.7% | yes |
| 16 | ene | B-stable-d0.0 | mnv3s-b1 | batch (t=0.3) | -0.29 / +8.1% | -0.25 [-0.53, +0.03] | 13.0% | R101 87%, MViT-S 10%, MNv3-L 2% | +7.7% | +0.07 [-0.18, +0.33] | -0.33 | +0.45 / -9.4% | no |
| 16 | ene | B-stable-d0.0 | mnv3s-b1 | sub (t=0.91) | +0.00 / +4.0% | +0.00 [+0.00, +0.00] | 0.0% | R101 100% | +4.3% | +0.00 [+0.00, +0.00] | -0.00 | -2.92 / +59.3% | no |
| 16 | ene | B-stable-d0.0 | mnv3s-b2 | batch (t=0.3) | -0.33 / +0.4% | -0.34 [-0.66, -0.01] | 20.8% | R101 79%, MViT-S 10%, MNv3-L 5%, EffB0 4% | +0.6% | +0.21 [-0.10, +0.55] | -0.58 | +1.60 / -20.5% | no |
| 16 | ene | B-stable-d0.0 | r8w2 | batch (t=0.3) | -0.72 / +18.5% | -0.95 [-1.44, -0.49] | 35.4% | R101 65%, EffB0 11%, MViT-S 9%, MNv3-L 7%, R50 6%, R34 1% | +18.4% | +0.12 [-0.31, +0.51] | -1.08 | +1.93 / -18.0% | yes |
| 16 | ene | B-stable-d0.0 | tiny | batch (t=0.3) | -0.52 / +16.9% | -0.51 [-0.87, -0.15] | 24.5% | R101 76%, MViT-S 9%, MNv3-L 7%, EffB0 5%, R50 3% | +16.4% | +0.21 [-0.14, +0.53] | -0.71 | +1.91 / -21.1% | yes |
| 16 | ene | B-stable-d0.0 | tiny | sub (t=0.99) | +0.00 / +6.3% | +0.00 [+0.00, +0.00] | 0.0% | R101 100% | +7.2% | +0.00 [+0.00, +0.00] | -0.00 | -2.85 / +58.4% | no |
| 16 | ene | B-stable-d0.02 | mnv3s-b1 | batch (t=0.3) | -0.29 / +8.1% | -0.25 [-0.53, +0.00] | 13.0% | R101 87%, MViT-S 10%, MNv3-L 2% | +7.7% | +0.07 [-0.22, +0.35] | -0.33 | +0.45 / -9.4% | no |
| 16 | ene | B-stable-d0.02 | mnv3s-b1 | sub (t=0.91) | +0.00 / +4.0% | +0.00 [+0.00, +0.00] | 0.0% | R101 100% | +4.3% | +0.00 [+0.00, +0.00] | -0.00 | -2.92 / +59.3% | no |
| 16 | ene | B-stable-d0.02 | mnv3s-b2 | batch (t=0.3) | -0.33 / +0.4% | -0.34 [-0.65, +0.01] | 20.8% | R101 79%, MViT-S 10%, MNv3-L 5%, EffB0 4% | +0.6% | +0.21 [-0.10, +0.55] | -0.58 | +1.60 / -20.5% | no |
| 16 | ene | B-stable-d0.02 | r8w2 | batch (t=0.3) | -0.72 / +18.5% | -0.95 [-1.41, -0.50] | 35.4% | R101 65%, EffB0 11%, MViT-S 9%, MNv3-L 7%, R50 6%, R34 1% | +18.4% | +0.12 [-0.26, +0.51] | -1.08 | +1.93 / -18.0% | yes |
| 16 | ene | B-stable-d0.02 | tiny | batch (t=0.3) | -0.52 / +16.9% | -0.51 [-0.89, -0.15] | 24.5% | R101 76%, MViT-S 9%, MNv3-L 7%, EffB0 5%, R50 3% | +16.4% | +0.21 [-0.14, +0.52] | -0.71 | +1.91 / -21.1% | yes |
| 16 | ene | B-stable-d0.02 | tiny | sub (t=0.99) | +0.00 / +6.3% | +0.00 [+0.00, +0.00] | 0.0% | R101 100% | +7.2% | +0.00 [+0.00, +0.00] | -0.00 | -2.85 / +58.4% | no |
| 16 | ene | B-stable-d0.05 | mnv3s-b1 | batch (t=0.57) | -0.80 / +14.0% | -0.94 [-1.45, -0.45] | 36.0% | R101 64%, MViT-S 29%, MNv3-L 6% | +13.1% | -0.05 [-0.44, +0.37] | -0.89 | +1.86 / -17.9% | no |
| 16 | ene | B-stable-d0.05 | mnv3s-b1 | sub (t=0.97) | +0.05 / +2.6% | +0.02 [+0.00, +0.05] | 0.2% | R101 100% | +3.1% | +0.03 [+0.00, +0.06] | -0.01 | -2.72 / +55.6% | no |
| 16 | ene | B-stable-d0.05 | mnv3s-b2 | batch (t=0.55) | -0.92 / +10.3% | -1.53 [-2.10, -0.93] | 50.9% | R101 49%, MViT-S 33%, MNv3-L 16%, EffB0 2% | +8.9% | -0.22 [-0.69, +0.24] | -1.31 | +1.18 / -11.6% | no |
| 16 | ene | B-stable-d0.05 | r8w2 | batch (t=0.57) | -0.91 / +19.7% | -1.15 [-1.67, -0.67] | 44.8% | R101 55%, MViT-S 24%, MNv3-L 13%, EffB0 4%, R50 2%, R34 1% | +19.7% | +0.11 [-0.32, +0.52] | -1.22 | +1.41 / -13.7% | yes |
| 16 | ene | B-stable-d0.05 | tiny | batch (t=0.56) | -0.86 / +22.1% | -1.14 [-1.62, -0.60] | 45.1% | R101 55%, MViT-S 24%, MNv3-L 18%, EffB0 2% | +22.6% | +0.06 [-0.37, +0.50] | -1.20 | +1.41 / -13.5% | yes |
| 32 | ene | A-semantic3 | mnv3s-b1 | batch (delta=0.025) | -0.38 / +1.5% | -0.61 [-0.96, -0.25] | 28.8% | R101 71%, MViT-S 29% | +0.3% | +0.06 [-0.28, +0.36] | -0.69 | +1.98 / -12.0% | yes |
| 32 | ene | A-semantic3 | r8w2 | batch (delta=0.025) | -0.34 / +5.1% | -0.73 [-1.17, -0.28] | 34.6% | R101 65%, MViT-S 35% | +4.2% | +0.10 [-0.24, +0.44] | -0.83 | +1.89 / -13.1% | yes |
| 32 | ene | A-semantic3 | tiny | batch (delta=0.025) | -0.42 / +9.6% | -0.84 [-1.32, -0.36] | 39.1% | R101 61%, MViT-S 39% | +9.0% | +0.09 [-0.27, +0.49] | -0.93 | +1.67 / -16.4% | yes |
| 32 | ene | A-semantic7 | mnv3s-b1 | batch (delta=0.025) | -0.73 / +9.4% | -0.97 [-1.55, -0.50] | 37.8% | R101 62%, MNv3-L 19%, MViT-S 19% | +9.9% | +0.02 [-0.41, +0.44] | -1.01 | +1.72 / -15.6% | yes |
| 32 | ene | A-semantic7 | mnv3s-b2 | batch (delta=0.025) | -0.80 / +2.9% | -0.96 [-1.46, -0.43] | 38.8% | R101 61%, MNv3-L 21%, MViT-S 17% | +3.0% | +0.08 [-0.33, +0.51] | -1.04 | +1.69 / -16.0% | yes |
| 32 | ene | A-semantic7 | r8w2 | batch (delta=0.025) | -0.96 / +19.0% | -1.27 [-1.80, -0.74] | 43.3% | R101 57%, MNv3-L 29%, MViT-S 14% | +17.1% | -0.07 [-0.52, +0.37] | -1.19 | +1.54 / -20.6% | yes |
| 32 | ene | A-semantic7 | tiny | batch (delta=0.025) | -0.77 / +18.0% | -0.97 [-1.47, -0.44] | 41.7% | R101 58%, MNv3-L 29%, MViT-S 13% | +19.7% | +0.18 [-0.22, +0.60] | -1.15 | +1.63 / -18.1% | yes |
| 32 | ene | A-superclass20 | mnv3s-b1 | batch (delta=0.025) | -0.70 / +10.3% | -1.13 [-1.64, -0.64] | 42.0% | R101 58%, MViT-S 22%, MNv3-L 20% | +11.5% | -0.03 [-0.45, +0.39] | -1.11 | +1.61 / -18.3% | yes |
| 32 | ene | A-superclass20 | mnv3s-b2 | batch (delta=0.025) | -0.88 / +7.3% | -1.11 [-1.58, -0.62] | 43.9% | R101 56%, MNv3-L 24%, MViT-S 20% | +5.7% | +0.07 [-0.36, +0.52] | -1.18 | +1.48 / -20.9% | yes |
| 32 | ene | A-superclass20 | r8w2 | batch (delta=0.025) | -0.98 / +22.0% | -1.32 [-1.86, -0.83] | 48.1% | R101 52%, MNv3-L 33%, MViT-S 15% | +20.0% | +0.03 [-0.38, +0.45] | -1.33 | +1.31 / -23.9% | yes |
| 32 | ene | A-superclass20 | tiny | batch (delta=0.02) | -0.15 / +1.9% | -0.43 [-0.74, -0.17] | 9.9% | R101 90%, MNv3-L 7%, MViT-S 3% | +2.3% | -0.13 [-0.44, +0.13] | -0.28 | -0.05 / -19.5% | yes |
| 32 | ene | A-vis-hand-10 | r8w2 | batch (delta=0.025) | -0.89 / +15.0% | -1.20 [-1.71, -0.72] | 42.9% | R101 57%, MNv3-L 22%, MViT-S 21% | +14.5% | -0.09 [-0.54, +0.35] | -1.14 | +1.54 / -20.3% | yes |
| 32 | ene | A-vis-r18in-10 | mnv3s-b1 | batch (delta=0.025) | -0.57 / +9.3% | -0.96 [-1.46, -0.50] | 38.5% | R101 62%, MViT-S 20%, MNv3-L 18% | +9.7% | +0.06 [-0.37, +0.47] | -1.02 | +1.70 / -15.9% | yes |
| 32 | ene | A-vis-r18in-10 | mnv3s-b2 | batch (delta=0.025) | -0.88 / +5.9% | -1.16 [-1.65, -0.66] | 41.0% | R101 59%, MNv3-L 22%, MViT-S 19% | +4.1% | -0.06 [-0.45, +0.34] | -1.10 | +1.65 / -17.6% | yes |
| 32 | ene | A-vis-r18in-10 | r8w2 | batch (delta=0.025) | -0.96 / +20.3% | -1.23 [-1.72, -0.72] | 49.7% | R101 50%, MNv3-L 27%, MViT-S 23% | +18.3% | +0.08 [-0.35, +0.51] | -1.33 | +1.27 / -25.2% | yes |
| 32 | ene | A-vis-r18in-10 | tiny | batch (delta=0.025) | -0.75 / +18.0% | -1.04 [-1.55, -0.56] | 39.7% | R101 60%, MNv3-L 23%, MViT-S 17% | +17.1% | +0.05 [-0.38, +0.45] | -1.07 | +1.69 / -16.6% | yes |
| 32 | ene | A-vis-r18in-5 | mnv3s-b1 | batch (delta=0.025) | -0.51 / +1.8% | -0.74 [-1.12, -0.34] | 29.2% | R101 71%, MViT-S 26%, MNv3-L 3% | +1.5% | -0.02 [-0.36, +0.35] | -0.71 | +1.95 / -12.0% | yes |
| 32 | ene | A-vis-r18in-5 | r8w2 | batch (delta=0.025) | -0.72 / +9.0% | -0.89 [-1.34, -0.48] | 36.9% | R101 63%, MViT-S 26%, MNv3-L 11% | +8.8% | +0.05 [-0.35, +0.41] | -0.94 | +1.82 / -14.5% | yes |
| 32 | ene | A-vis-r18in-5 | tiny | batch (delta=0.025) | -0.75 / +12.0% | -1.07 [-1.53, -0.65] | 37.2% | R101 63%, MViT-S 30%, MNv3-L 7% | +10.9% | -0.16 [-0.54, +0.22] | -0.93 | +1.78 / -14.7% | yes |
| 32 | ene | B-class-d0.0 | mnv3s-b1 | batch (t=0.36) | -0.92 / +14.3% | -1.04 [-1.56, -0.51] | 40.4% | R101 60%, MNv3-L 24%, EffB0 15%, MViT-S 2% | +13.4% | +0.22 [-0.18, +0.65] | -1.25 | +1.72 / -17.2% | yes |
| 32 | ene | B-class-d0.0 | r8w2 | batch (t=0.37) | -0.94 / +16.4% | -1.27 [-1.81, -0.74] | 40.4% | R101 60%, MNv3-L 22%, EffB0 13%, R34 2%, MViT-S 2%, R18 1% | +15.6% | +0.02 [-0.44, +0.49] | -1.29 | +1.72 / -17.2% | yes |
| 32 | ene | B-class-d0.0 | tiny | batch (t=0.37) | -0.92 / +17.2% | -1.12 [-1.60, -0.70] | 33.3% | R101 67%, MNv3-L 22%, EffB0 11% | +15.6% | -0.09 [-0.49, +0.27] | -1.03 | +1.92 / -12.6% | yes |
| 32 | ene | B-class-d0.02 | mnv3s-b1 | batch (t=0.43) | -0.71 / +11.1% | -0.88 [-1.29, -0.50] | 26.9% | R101 73%, MNv3-L 21%, MViT-S 5% | +7.2% | -0.12 [-0.50, +0.23] | -0.77 | +1.99 / -12.1% | yes |
| 32 | ene | B-class-d0.02 | mnv3s-b2 | batch (t=0.42) | -0.98 / +10.6% | -1.40 [-1.92, -0.88] | 47.1% | R101 53%, MNv3-L 35%, MViT-S 10% | +10.8% | -0.04 [-0.48, +0.39] | -1.34 | +1.29 / -23.1% | yes |
| 32 | ene | B-class-d0.02 | r8w2 | batch (t=0.45) | -0.90 / +16.9% | -1.02 [-1.50, -0.56] | 34.0% | R101 66%, MNv3-L 21%, MViT-S 6%, EffB0 4%, R34 2% | +12.2% | -0.03 [-0.46, +0.41] | -1.00 | +1.92 / -12.8% | yes |
| 32 | ene | B-class-d0.02 | tiny | batch (t=0.43) | -0.99 / +19.6% | -0.89 [-1.36, -0.43] | 36.9% | R101 63%, MNv3-L 25%, MViT-S 10%, EffB0 1% | +17.1% | +0.13 [-0.24, +0.55] | -1.03 | +1.82 / -14.5% | yes |
| 32 | ene | B-class-d0.05 | mnv3s-b1 | batch (t=0.68) | -0.93 / +15.0% | -1.64 [-2.21, -1.10] | 55.1% | MViT-S 45%, R101 45%, MNv3-L 10% | +12.1% | -0.26 [-0.66, +0.17] | -1.37 | +0.90 / -26.0% | yes |
| 32 | ene | B-class-d0.05 | mnv3s-b2 | batch (t=0.69) | -0.83 / +5.4% | -1.01 [-1.52, -0.49] | 47.8% | R101 52%, MViT-S 38%, MNv3-L 10% | +1.9% | +0.17 [-0.25, +0.58] | -1.20 | +1.29 / -23.5% | yes |
| 32 | ene | B-class-d0.05 | r8w2 | batch (t=0.69) | -0.91 / +16.2% | -1.16 [-1.73, -0.64] | 43.9% | R101 56%, MViT-S 22%, MNv3-L 20%, R34 2% | +14.6% | +0.03 [-0.40, +0.43] | -1.19 | +1.48 / -20.9% | yes |
| 32 | ene | B-class-d0.05 | tiny | batch (t=0.69) | -0.86 / +15.3% | -0.83 [-1.30, -0.42] | 39.7% | R101 60%, MViT-S 22%, MNv3-L 17% | +15.2% | +0.20 [-0.21, +0.58] | -1.05 | +1.69 / -16.6% | yes |
| 32 | ene | B-stable-d0.0 | r8w2 | batch (t=0.3) | -0.33 / +4.4% | -0.74 [-1.17, -0.35] | 23.1% | R101 77%, MViT-S 11%, MNv3-L 7%, EffB0 5% | +3.6% | -0.11 [-0.47, +0.26] | -0.65 | +1.87 / -15.4% | yes |
| 32 | ene | B-stable-d0.0 | tiny | batch (t=0.3) | -0.25 / +3.0% | -0.41 [-0.74, -0.11] | 11.9% | R101 88%, MViT-S 9%, MNv3-L 3% | +1.3% | -0.13 [-0.47, +0.16] | -0.30 | +0.34 / -21.7% | yes |
| 32 | ene | B-stable-d0.02 | r8w2 | batch (t=0.3) | -0.33 / +4.4% | -0.74 [-1.15, -0.34] | 23.1% | R101 77%, MViT-S 11%, MNv3-L 7%, EffB0 5% | +3.6% | -0.11 [-0.47, +0.27] | -0.65 | +1.87 / -15.4% | yes |
| 32 | ene | B-stable-d0.02 | tiny | batch (t=0.3) | -0.25 / +3.0% | -0.41 [-0.75, -0.10] | 11.9% | R101 88%, MViT-S 9%, MNv3-L 3% | +1.3% | -0.13 [-0.48, +0.14] | -0.30 | +0.34 / -21.7% | yes |
| 32 | ene | B-stable-d0.05 | mnv3s-b1 | batch (t=0.55) | -0.97 / +14.4% | -1.42 [-2.01, -0.82] | 57.1% | MViT-S 50%, R101 43%, MNv3-L 7% | +11.8% | -0.02 [-0.44, +0.39] | -1.40 | +0.85 / -25.1% | yes |
| 32 | ene | B-stable-d0.05 | mnv3s-b2 | batch (t=0.55) | -0.80 / +4.8% | -1.35 [-1.88, -0.87] | 50.6% | R101 49%, MViT-S 40%, MNv3-L 10% | +2.9% | -0.07 [-0.52, +0.36] | -1.26 | +1.19 / -25.8% | yes |
| 32 | ene | B-stable-d0.05 | r8w2 | batch (t=0.55) | -0.90 / +15.2% | -1.36 [-1.88, -0.81] | 51.3% | R101 49%, MViT-S 30%, MNv3-L 19% | +16.4% | -0.03 [-0.45, +0.43] | -1.35 | +1.13 / -26.4% | yes |
| 32 | ene | B-stable-d0.05 | tiny | batch (t=0.55) | -0.90 / +18.5% | -1.07 [-1.71, -0.49] | 53.2% | R101 47%, MViT-S 35%, MNv3-L 19% | +19.9% | +0.26 [-0.23, +0.67] | -1.37 | +0.99 / -26.5% | yes |
| 32 | lat | A-semantic7 | r8w2 | batch (delta=0.025) | -0.96 / +3.8% | -1.27 [-1.82, -0.77] | 43.3% | R101 57%, MNv3-L 29%, MViT-S 14% | +1.9% | -0.07 [-0.52, +0.37] | -1.19 | +1.54 / -50.6% | yes |
| 32 | lat | A-semantic7 | tiny | batch (delta=0.025) | -0.77 / +2.5% | -0.97 [-1.49, -0.45] | 41.7% | R101 58%, MNv3-L 29%, MViT-S 13% | +4.1% | +0.18 [-0.24, +0.62] | -1.15 | +1.63 / -50.1% | yes |
| 32 | lat | A-superclass20 | r8w2 | batch (delta=0.025) | -0.98 / +6.6% | -1.32 [-1.82, -0.78] | 48.1% | R101 52%, MNv3-L 33%, MViT-S 15% | +4.8% | +0.03 [-0.38, +0.47] | -1.33 | +1.31 / -51.2% | yes |
| 32 | lat | A-vis-hand-10 | r8w2 | batch (delta=0.025) | -0.89 / +0.2% | -1.20 [-1.74, -0.71] | 42.9% | R101 57%, MNv3-L 22%, MViT-S 21% | -0.3% | -0.09 [-0.52, +0.32] | -1.14 | +1.54 / -50.4% | yes |
| 32 | lat | A-vis-r18in-10 | r8w2 | batch (delta=0.025) | -0.96 / +5.3% | -1.23 [-1.73, -0.74] | 49.7% | R101 50%, MNv3-L 27%, MViT-S 23% | +3.5% | +0.08 [-0.33, +0.51] | -1.33 | +1.27 / -51.8% | yes |
| 32 | lat | A-vis-r18in-10 | tiny | batch (delta=0.025) | -0.75 / +2.8% | -1.04 [-1.55, -0.56] | 39.7% | R101 60%, MNv3-L 23%, MViT-S 17% | +1.7% | +0.05 [-0.38, +0.47] | -1.07 | +1.69 / -49.4% | yes |
| 32 | lat | B-class-d0.0 | mnv3s-b1 | batch (t=0.36) | -0.92 / +1.8% | -1.05 [-1.55, -0.53] | 40.4% | R101 60%, MNv3-L 24%, EffB0 14%, MViT-S 2% | +0.7% | +0.21 [-0.24, +0.59] | -1.25 | +1.72 / -49.4% | yes |
| 32 | lat | B-class-d0.0 | r8w2 | batch (t=0.37) | -0.95 / +3.5% | -1.25 [-1.79, -0.76] | 40.4% | R101 60%, MNv3-L 22%, EffB0 13%, R34 2%, MViT-S 2%, R18 1%, R50 1% | +3.0% | +0.03 [-0.36, +0.48] | -1.29 | +1.72 / -49.4% | yes |
| 32 | lat | B-class-d0.0 | tiny | batch (t=0.37) | -0.92 / +3.8% | -1.12 [-1.62, -0.69] | 33.3% | R101 67%, MNv3-L 22%, EffB0 11% | +1.4% | -0.09 [-0.48, +0.25] | -1.03 | +1.92 / -50.7% | yes |
| 32 | lat | B-class-d0.02 | r8w2 | batch (t=0.45) | -0.90 / +2.5% | -1.02 [-1.47, -0.56] | 34.0% | R101 66%, MNv3-L 21%, MViT-S 6%, EffB0 4%, R34 2% | -2.0% | -0.03 [-0.46, +0.39] | -1.00 | +1.92 / -49.9% | yes |
| 32 | lat | B-class-d0.02 | tiny | batch (t=0.43) | -0.99 / +4.2% | -0.89 [-1.39, -0.44] | 36.9% | R101 63%, MNv3-L 25%, MViT-S 10%, EffB0 1% | +1.6% | +0.13 [-0.32, +0.55] | -1.03 | +1.82 / -49.4% | yes |
| 32 | lat | B-class-d0.05 | mnv3s-b1 | batch (t=0.68) | -0.93 / +2.0% | -1.64 [-2.20, -1.11] | 55.1% | MViT-S 45%, R101 45%, MNv3-L 10% | -1.1% | -0.26 [-0.67, +0.14] | -1.37 | +0.90 / -50.0% | yes |
| 32 | lat | B-class-d0.05 | r8w2 | batch (t=0.69) | -0.91 / +2.4% | -1.16 [-1.67, -0.68] | 43.9% | R101 56%, MViT-S 22%, MNv3-L 20%, R34 2% | +0.3% | +0.03 [-0.38, +0.47] | -1.19 | +1.48 / -50.1% | yes |
| 32 | lat | B-class-d0.05 | tiny | batch (t=0.69) | -0.86 / +0.3% | -0.83 [-1.30, -0.36] | 39.7% | R101 60%, MViT-S 22%, MNv3-L 17% | +0.2% | +0.20 [-0.21, +0.61] | -1.05 | +1.69 / -49.4% | yes |
| 32 | lat | B-stable-d0.05 | mnv3s-b1 | batch (t=0.55) | -0.97 / +1.7% | -1.42 [-2.02, -0.78] | 57.1% | MViT-S 50%, R101 43%, MNv3-L 7% | -1.1% | -0.02 [-0.46, +0.45] | -1.40 | +0.85 / -49.2% | yes |
| 32 | lat | B-stable-d0.05 | r8w2 | batch (t=0.55) | -0.90 / +0.9% | -1.36 [-1.96, -0.79] | 51.3% | R101 49%, MViT-S 30%, MNv3-L 19% | +2.4% | -0.03 [-0.49, +0.42] | -1.35 | +1.13 / -51.0% | yes |
| 32 | lat | B-stable-d0.05 | tiny | batch (t=0.55) | -0.90 / +3.8% | -1.07 [-1.63, -0.51] | 53.2% | R101 47%, MViT-S 35%, MNv3-L 19% | +5.3% | +0.26 [-0.20, +0.73] | -1.37 | +0.99 / -50.7% | yes |
| 64 | ene | A-semantic3 | mnv3s-b1 | batch (delta=0.025) | -0.28 / +5.4% | -0.52 [-1.03, -0.08] | 21.8% | R101 78%, MViT-S 22% | +3.5% | -0.04 [-0.46, +0.35] | -0.52 | +1.68 / +31.6% | no |
| 64 | ene | A-semantic3 | mnv3s-b2 | batch (delta=0.025) | -0.33 / +4.5% | -0.35 [-0.82, +0.13] | 26.9% | R101 73%, MViT-S 27% | +2.4% | +0.28 [-0.15, +0.70] | -0.64 | +1.99 / +30.3% | no |
| 64 | ene | A-semantic3 | r8w2 | batch (delta=0.025) | -0.38 / +10.9% | -0.48 [-1.02, +0.05] | 32.7% | R101 67%, MViT-S 33% | +10.9% | +0.29 [-0.16, +0.73] | -0.78 | +1.93 / +30.7% | no |
| 64 | ene | A-semantic3 | tiny | batch (delta=0.025) | -0.50 / +18.9% | -0.86 [-1.40, -0.27] | 35.3% | R101 65%, MViT-S 35% | +17.2% | -0.05 [-0.51, +0.42] | -0.84 | +1.92 / +30.6% | no |
| 64 | ene | A-semantic7 | mnv3s-b1 | batch (delta=0.025) | -0.47 / +11.2% | -0.68 [-1.16, -0.19] | 32.7% | R101 67%, MViT-S 21%, MNv3-L 12% | +11.0% | +0.10 [-0.31, +0.49] | -0.84 | +1.93 / +30.7% | no |
| 64 | ene | A-semantic7 | mnv3s-b2 | batch (delta=0.025) | -0.53 / +8.2% | -0.70 [-1.22, -0.21] | 33.3% | R101 67%, MViT-S 17%, MNv3-L 16% | +8.8% | +0.16 [-0.34, +0.61] | -0.88 | +1.91 / +30.6% | no |
| 64 | ene | A-semantic7 | mnv3s-full | batch (delta=0.025) | -0.79 / +11.0% | -0.90 [-1.44, -0.40] | 45.5% | R101 54%, MNv3-L 23%, MViT-S 22% | +9.4% | +0.31 [-0.17, +0.77] | -1.21 | +1.38 / +26.7% | no |
| 64 | ene | A-semantic7 | r8w2 | batch (delta=0.025) | -0.67 / +22.7% | -0.91 [-1.45, -0.42] | 37.8% | R101 62%, MNv3-L 21%, MViT-S 17% | +17.9% | +0.08 [-0.40, +0.51] | -1.01 | +1.72 / +29.6% | no |
| 64 | ene | A-semantic7 | tiny | batch (delta=0.025) | -0.54 / +20.9% | -0.72 [-1.21, -0.19] | 37.2% | R101 63%, MViT-S 21%, MNv3-L 17% | +21.8% | +0.24 [-0.18, +0.64] | -0.97 | +1.78 / +30.0% | no |
| 64 | ene | A-superclass20 | mnv3s-b1 | batch (delta=0.025) | -0.45 / +11.8% | -0.54 [-1.04, -0.04] | 32.1% | R101 68%, MViT-S 21%, MNv3-L 11% | +10.5% | +0.23 [-0.22, +0.65] | -0.82 | +1.90 / +31.6% | no |
| 64 | ene | A-superclass20 | mnv3s-b2 | batch (delta=0.025) | -0.72 / +13.9% | -0.85 [-1.42, -0.32] | 34.6% | R101 65%, MNv3-L 20%, MViT-S 15% | +10.2% | +0.06 [-0.41, +0.50] | -0.93 | +1.89 / +30.5% | no |
| 64 | ene | A-superclass20 | mnv3s-full | batch (delta=0.025) | -0.63 / +9.9% | -0.85 [-1.42, -0.35] | 41.7% | R101 58%, MNv3-L 27%, MViT-S 15% | +8.5% | +0.27 [-0.18, +0.68] | -1.14 | +1.63 / +29.1% | no |
| 64 | ene | A-superclass20 | r8w2 | batch (delta=0.025) | -0.89 / +26.7% | -1.20 [-1.79, -0.66] | 39.7% | R101 60%, MNv3-L 26%, MViT-S 13% | +19.9% | -0.12 [-0.62, +0.36] | -1.09 | +1.69 / +29.2% | no |
| 64 | ene | A-superclass20 | tiny | batch (delta=0.025) | -0.73 / +24.8% | -0.80 [-1.28, -0.35] | 36.5% | R101 63%, MNv3-L 22%, MViT-S 14% | +22.8% | +0.19 [-0.22, +0.59] | -0.99 | +1.83 / +30.6% | no |
| 64 | ene | A-vis-hand-10 | mnv3s-b1 | batch (delta=0.025) | -0.92 / +18.9% | -1.15 [-1.67, -0.63] | 39.7% | R101 60%, MViT-S 24%, MNv3-L 15% | +15.0% | -0.12 [-0.58, +0.34] | -1.03 | +1.69 / +29.2% | no |
| 64 | ene | A-vis-hand-10 | mnv3s-b1 | sub (delta=0.02) | -0.74 / +1.1% | -0.82 [-1.30, -0.36] | 36.2% | R101 64%, MNv3-L 24%, R18 12% | +0.6% | +0.50 [+0.06, +0.91] | -1.27 | +1.86 / +30.6% | no |
| 64 | ene | A-vis-hand-10 | mnv3s-full | batch (delta=0.025) | -0.86 / +8.0% | -1.42 [-2.07, -0.86] | 40.4% | R101 60%, MViT-S 24%, MNv3-L 16% | +5.5% | -0.39 [-0.92, +0.08] | -1.05 | +1.72 / +29.0% | no |
| 64 | ene | A-vis-hand-10 | r8w2 | batch (delta=0.025) | -0.82 / +18.3% | -1.12 [-1.59, -0.64] | 39.1% | R101 61%, MViT-S 26%, MNv3-L 13% | +16.8% | -0.08 [-0.52, +0.34] | -1.00 | +1.67 / +29.3% | no |
| 64 | ene | A-vis-hand-10 | tiny | batch (delta=0.02) | -0.02 / +1.7% | +0.00 [+0.00, +0.00] | 0.0% | R101 100% | +1.3% | +0.00 [+0.00, +0.00] | +0.00 | - | no |
| 64 | ene | A-vis-hand-10 | tiny | sub (delta=0.02) | -0.64 / +6.8% | -0.89 [-1.34, -0.44] | 34.4% | R101 66%, MNv3-L 22%, R18 12% | +8.3% | +0.39 [-0.01, +0.75] | -1.21 | +1.92 / +30.5% | no |
| 64 | ene | A-vis-r18in-10 | mnv3s-b1 | batch (delta=0.025) | -0.53 / +12.2% | -0.47 [-0.97, +0.05] | 26.3% | R101 74%, MViT-S 17%, MNv3-L 10% | +7.6% | +0.16 [-0.25, +0.58] | -0.68 | +2.04 / +30.6% | no |
| 64 | ene | A-vis-r18in-10 | mnv3s-b2 | batch (delta=0.025) | -0.59 / +12.9% | -0.39 [-0.93, +0.15] | 33.3% | R101 67%, MViT-S 23%, MNv3-L 10% | +7.5% | +0.40 [-0.05, +0.86] | -0.85 | +1.91 / +30.6% | no |
| 64 | ene | A-vis-r18in-10 | mnv3s-full | batch (delta=0.025) | -0.61 / +9.2% | -0.82 [-1.36, -0.27] | 38.5% | R101 62%, MViT-S 20%, MNv3-L 19% | +5.2% | +0.16 [-0.30, +0.63] | -1.02 | +1.70 / +29.3% | no |
| 64 | ene | A-vis-r18in-10 | r8w2 | batch (delta=0.025) | -0.72 / +24.8% | -0.94 [-1.52, -0.33] | 41.0% | R101 59%, MViT-S 22%, MNv3-L 19% | +18.8% | +0.10 [-0.36, +0.60] | -1.08 | +1.65 / +28.7% | no |
| 64 | ene | A-vis-r18in-10 | tiny | batch (delta=0.025) | -0.65 / +23.7% | -0.48 [-0.91, -0.01] | 33.3% | R101 67%, MViT-S 23%, MNv3-L 10% | +18.6% | +0.32 [-0.05, +0.71] | -0.85 | +1.91 / +30.6% | no |
| 64 | ene | A-vis-r18in-5 | mnv3s-b1 | batch (delta=0.025) | -0.26 / +5.5% | -0.35 [-0.84, +0.15] | 21.2% | R101 79%, MViT-S 21% | +3.3% | +0.13 [-0.33, +0.55] | -0.51 | +1.63 / +32.0% | no |
| 64 | ene | A-vis-r18in-5 | mnv3s-b2 | batch (delta=0.025) | -0.34 / +5.4% | -0.49 [-1.01, +0.00] | 30.8% | R101 69%, MViT-S 29%, MNv3-L 1% | +4.4% | +0.23 [-0.23, +0.65] | -0.74 | +1.94 / +30.7% | no |
| 64 | ene | A-vis-r18in-5 | r8w2 | batch (delta=0.025) | -0.42 / +14.0% | -0.88 [-1.37, -0.38] | 34.6% | R101 65%, MViT-S 28%, MNv3-L 6% | +13.2% | -0.05 [-0.51, +0.38] | -0.86 | +1.89 / +30.5% | no |
| 64 | ene | A-vis-r18in-5 | tiny | batch (delta=0.025) | -0.43 / +19.5% | -0.59 [-1.08, -0.08] | 34.0% | R101 66%, MViT-S 32%, MNv3-L 2% | +17.1% | +0.22 [-0.21, +0.64] | -0.82 | +1.92 / +30.6% | no |
| 64 | ene | B-class-d0.0 | mnv3s-b1 | batch (t=0.36) | -0.81 / +16.9% | -1.11 [-1.68, -0.57] | 32.7% | R101 67%, EffB0 17%, MNv3-L 14%, MViT-S 1% | +14.3% | -0.10 [-0.58, +0.42] | -1.03 | +1.93 / +30.7% | no |
| 64 | ene | B-class-d0.0 | mnv3s-b2 | batch (t=0.36) | -0.71 / +12.9% | -1.21 [-1.76, -0.66] | 30.8% | R101 69%, MNv3-L 17%, EffB0 13% | +10.1% | -0.23 [-0.69, +0.22] | -0.96 | +1.94 / +30.7% | no |
| 64 | ene | B-class-d0.0 | mnv3s-full | batch (t=0.36) | -0.60 / +6.4% | -0.58 [-1.09, -0.12] | 30.8% | R101 69%, MNv3-L 17%, EffB0 8%, MViT-S 4%, R50 2% | +2.5% | +0.35 [-0.07, +0.76] | -0.92 | +1.94 / +30.7% | no |
| 64 | ene | B-class-d0.0 | r8w2 | batch (t=0.37) | -0.79 / +18.0% | -0.93 [-1.44, -0.48] | 33.3% | R101 67%, MNv3-L 24%, EffB0 9% | +17.8% | +0.09 [-0.35, +0.52] | -1.01 | +1.91 / +30.6% | no |
| 64 | ene | B-class-d0.0 | tiny | batch (t=0.37) | -0.58 / +20.2% | -1.02 [-1.53, -0.54] | 25.6% | R101 74%, MNv3-L 13%, EffB0 12% | +17.6% | -0.20 [-0.64, +0.24] | -0.80 | +2.01 / +30.4% | no |
| 64 | ene | B-class-d0.0 | tiny | sub (t=0.99) | +0.00 / +0.3% | +0.00 [+0.00, +0.00] | 0.0% | R101 100% | +0.7% | +0.00 [+0.00, +0.00] | -0.00 | -2.85 / +72.6% | no |
| 64 | ene | B-class-d0.02 | mnv3s-b1 | batch (t=0.43) | -0.48 / +9.1% | -0.64 [-1.13, -0.16] | 21.8% | R101 78%, MNv3-L 18%, MViT-S 4% | +7.4% | -0.04 [-0.47, +0.36] | -0.62 | +1.68 / +31.6% | no |
| 64 | ene | B-class-d0.02 | mnv3s-b2 | batch (t=0.42) | -0.78 / +15.3% | -1.22 [-1.81, -0.67] | 42.3% | R101 58%, MNv3-L 31%, MViT-S 9%, EffB0 2% | +16.6% | +0.00 [-0.44, +0.47] | -1.20 | +1.57 / +28.6% | no |
| 64 | ene | B-class-d0.02 | mnv3s-full | batch (t=0.43) | -0.92 / +11.2% | -1.05 [-1.66, -0.50] | 42.9% | R101 57%, MNv3-L 31%, MViT-S 7%, EffB0 3%, R50 1% | +10.5% | +0.18 [-0.32, +0.65] | -1.24 | +1.54 / +28.4% | no |
| 64 | ene | B-class-d0.02 | r8w2 | batch (t=0.44) | -0.83 / +21.7% | -0.84 [-1.34, -0.35] | 31.4% | R101 69%, MNv3-L 22%, MViT-S 7%, EffB0 2% | +15.6% | +0.05 [-0.37, +0.47] | -0.89 | +1.94 / +30.8% | no |
| 64 | ene | B-class-d0.02 | tiny | batch (t=0.43) | -0.73 / +22.3% | -0.73 [-1.23, -0.25] | 30.1% | R101 70%, MNv3-L 15%, MViT-S 15% | +18.3% | +0.09 [-0.35, +0.51] | -0.80 | +1.92 / +30.7% | no |
| 64 | ene | B-class-d0.05 | mnv3s-b1 | batch (t=0.68) | -0.88 / +25.1% | -1.29 [-1.98, -0.61] | 55.8% | MViT-S 53%, R101 44%, MNv3-L 3% | +19.6% | -0.00 [-0.46, +0.49] | -1.34 | +0.89 / +17.7% | no |
| 64 | ene | B-class-d0.05 | mnv3s-b2 | batch (t=0.69) | -0.79 / +16.4% | -1.03 [-1.67, -0.46] | 41.7% | R101 58%, MViT-S 37%, MNv3-L 5% | +10.2% | -0.01 [-0.48, +0.48] | -1.02 | +1.63 / +29.1% | no |
| 64 | ene | B-class-d0.05 | mnv3s-full | batch (t=0.68) | -0.77 / +13.8% | -1.16 [-1.76, -0.56] | 55.8% | R101 44%, MViT-S 30%, MNv3-L 26% | +14.6% | +0.33 [-0.17, +0.79] | -1.47 | +0.89 / +17.7% | no |
| 64 | ene | B-class-d0.05 | r8w2 | batch (t=0.68) | -0.89 / +24.5% | -1.09 [-1.66, -0.56] | 47.4% | R101 53%, MViT-S 34%, MNv3-L 13% | +20.5% | +0.12 [-0.34, +0.60] | -1.20 | +1.29 / +25.5% | no |
| 64 | ene | B-class-d0.05 | tiny | batch (t=0.68) | -0.81 / +28.2% | -1.08 [-1.70, -0.47] | 51.3% | R101 49%, MViT-S 38%, MNv3-L 13% | +27.5% | +0.22 [-0.27, +0.69] | -1.29 | +1.13 / +23.7% | no |
| 64 | ene | B-stable-d0.0 | r8w2 | batch (t=0.3) | -0.25 / +4.0% | -0.31 [-0.63, -0.07] | 11.5% | R101 88%, MViT-S 8%, MNv3-L 4% | +2.2% | -0.01 [-0.31, +0.24] | -0.30 | +0.35 / +35.2% | no |
| 64 | ene | B-stable-d0.0 | tiny | batch (t=0.3) | -0.05 / +4.2% | -0.39 [-0.82, -0.01] | 8.3% | R101 92%, MViT-S 6%, MNv3-L 2% | +5.6% | -0.18 [-0.56, +0.19] | -0.22 | -0.32 / +33.4% | no |
| 64 | ene | B-stable-d0.02 | r8w2 | batch (t=0.3) | -0.25 / +4.0% | -0.31 [-0.63, -0.06] | 11.5% | R101 88%, MViT-S 8%, MNv3-L 4% | +2.2% | -0.01 [-0.31, +0.23] | -0.30 | +0.35 / +35.2% | no |
| 64 | ene | B-stable-d0.02 | tiny | batch (t=0.3) | -0.05 / +4.2% | -0.39 [-0.81, -0.05] | 8.3% | R101 92%, MViT-S 6%, MNv3-L 2% | +5.6% | -0.18 [-0.58, +0.16] | -0.22 | -0.32 / +33.4% | no |
| 64 | ene | B-stable-d0.05 | mnv3s-b1 | batch (t=0.55) | -0.77 / +24.6% | -1.58 [-2.30, -0.87] | 61.5% | MViT-S 60%, R101 38%, MNv3-L 1% | +21.8% | -0.14 [-0.59, +0.26] | -1.47 | +0.70 / +12.2% | no |
| 64 | ene | B-stable-d0.05 | mnv3s-b2 | batch (t=0.55) | -0.74 / +17.0% | -1.45 [-2.12, -0.83] | 48.7% | R101 51%, MViT-S 46%, MNv3-L 3% | +12.9% | -0.28 [-0.73, +0.16] | -1.17 | +1.29 / +24.4% | no |
| 64 | ene | B-stable-d0.05 | mnv3s-full | batch (t=0.55) | -0.94 / +14.1% | -1.30 [-1.95, -0.70] | 51.9% | R101 48%, MViT-S 33%, MNv3-L 19% | +11.5% | +0.06 [-0.46, +0.54] | -1.34 | +1.09 / +23.2% | no |
| 64 | ene | B-stable-d0.05 | r8w2 | batch (t=0.54) | -0.90 / +23.6% | -1.52 [-2.17, -0.92] | 54.5% | R101 46%, MViT-S 40%, MNv3-L 14% | +23.9% | -0.17 [-0.68, +0.36] | -1.37 | +0.92 / +18.9% | no |
| 64 | ene | B-stable-d0.05 | tiny | batch (t=0.54) | -0.92 / +34.1% | -1.49 [-2.13, -0.86] | 59.0% | MViT-S 44%, R101 41%, MNv3-L 15% | +31.4% | +0.01 [-0.50, +0.49] | -1.48 | +0.82 / +15.0% | no |
| 64 | lat | A-semantic3 | mnv3s-b1 | batch (delta=0.025) | -0.28 / +6.1% | -0.52 [-0.98, -0.03] | 21.8% | R101 78%, MViT-S 22% | +4.0% | -0.04 [-0.45, +0.37] | -0.52 | +1.68 / +15.7% | no |
| 64 | lat | A-semantic3 | mnv3s-b2 | batch (delta=0.025) | -0.33 / +2.3% | -0.35 [-0.84, +0.15] | 26.9% | R101 73%, MViT-S 27% | -0.0% | +0.28 [-0.14, +0.67] | -0.64 | +1.99 / +17.0% | no |
| 64 | lat | A-semantic3 | r8w2 | batch (delta=0.025) | -0.38 / +9.4% | -0.48 [-1.06, +0.08] | 32.7% | R101 67%, MViT-S 33% | +9.4% | +0.29 [-0.17, +0.75] | -0.78 | +1.93 / +18.4% | no |
| 64 | lat | A-semantic3 | tiny | batch (delta=0.025) | -0.50 / +14.3% | -0.86 [-1.45, -0.25] | 35.3% | R101 65%, MViT-S 35% | +12.5% | -0.05 [-0.52, +0.40] | -0.84 | +1.92 / +19.7% | no |
| 64 | lat | A-semantic7 | mnv3s-b1 | batch (delta=0.025) | -0.47 / +12.6% | -0.68 [-1.19, -0.21] | 32.7% | R101 67%, MViT-S 21%, MNv3-L 12% | +12.3% | +0.10 [-0.31, +0.51] | -0.84 | +1.93 / +18.4% | no |
| 64 | lat | A-semantic7 | mnv3s-b2 | batch (delta=0.025) | -0.53 / +6.7% | -0.70 [-1.21, -0.18] | 33.3% | R101 67%, MViT-S 17%, MNv3-L 16% | +7.3% | +0.16 [-0.35, +0.56] | -0.88 | +1.91 / +18.9% | no |
| 64 | lat | A-semantic7 | r8w2 | batch (delta=0.025) | -0.67 / +22.7% | -0.91 [-1.46, -0.41] | 37.8% | R101 62%, MNv3-L 21%, MViT-S 17% | +17.5% | +0.08 [-0.38, +0.52] | -1.01 | +1.72 / +20.0% | yes |
| 64 | lat | A-semantic7 | tiny | batch (delta=0.025) | -0.54 / +17.0% | -0.72 [-1.21, -0.18] | 37.2% | R101 63%, MViT-S 21%, MNv3-L 17% | +17.9% | +0.24 [-0.20, +0.66] | -0.97 | +1.78 / +20.1% | no |
| 64 | lat | A-superclass20 | mnv3s-b1 | batch (delta=0.025) | -0.45 / +13.3% | -0.54 [-1.02, -0.05] | 32.1% | R101 68%, MViT-S 21%, MNv3-L 11% | +11.8% | +0.23 [-0.20, +0.64] | -0.82 | +1.90 / +18.9% | no |
| 64 | lat | A-superclass20 | mnv3s-b2 | batch (delta=0.025) | -0.72 / +12.9% | -0.85 [-1.39, -0.32] | 34.6% | R101 65%, MNv3-L 20%, MViT-S 15% | +9.0% | +0.06 [-0.44, +0.49] | -0.93 | +1.89 / +19.7% | no |
| 64 | lat | A-superclass20 | r8w2 | batch (delta=0.025) | -0.89 / +27.3% | -1.20 [-1.79, -0.68] | 39.7% | R101 60%, MNv3-L 26%, MViT-S 13% | +19.8% | -0.12 [-0.63, +0.33] | -1.09 | +1.69 / +20.5% | yes |
| 64 | lat | A-superclass20 | tiny | batch (delta=0.025) | -0.73 / +21.3% | -0.80 [-1.29, -0.35] | 36.5% | R101 63%, MNv3-L 22%, MViT-S 14% | +19.2% | +0.19 [-0.20, +0.62] | -0.99 | +1.83 / +20.0% | yes |
| 64 | lat | A-vis-hand-10 | mnv3s-b1 | batch (delta=0.025) | -0.92 / +21.0% | -1.15 [-1.71, -0.64] | 39.7% | R101 60%, MViT-S 24%, MNv3-L 15% | +16.7% | -0.12 [-0.60, +0.32] | -1.03 | +1.69 / +20.5% | yes |
| 64 | lat | A-vis-hand-10 | r8w2 | batch (delta=0.025) | -0.82 / +17.6% | -1.12 [-1.63, -0.66] | 39.1% | R101 61%, MViT-S 26%, MNv3-L 13% | +16.0% | -0.08 [-0.56, +0.34] | -1.00 | +1.67 / +19.8% | no |
| 64 | lat | A-vis-r18in-10 | mnv3s-b1 | batch (delta=0.025) | -0.53 / +13.6% | -0.47 [-1.00, +0.01] | 26.3% | R101 74%, MViT-S 17%, MNv3-L 10% | +8.7% | +0.16 [-0.28, +0.58] | -0.68 | +2.04 / +16.6% | no |
| 64 | lat | A-vis-r18in-10 | mnv3s-b2 | batch (delta=0.025) | -0.59 / +11.6% | -0.39 [-0.92, +0.12] | 33.3% | R101 67%, MViT-S 23%, MNv3-L 10% | +5.8% | +0.40 [-0.05, +0.85] | -0.85 | +1.91 / +18.9% | no |
| 64 | lat | A-vis-r18in-10 | r8w2 | batch (delta=0.025) | -0.72 / +24.9% | -0.94 [-1.53, -0.31] | 41.0% | R101 59%, MViT-S 22%, MNv3-L 19% | +18.3% | +0.10 [-0.38, +0.58] | -1.08 | +1.65 / +20.5% | yes |
| 64 | lat | A-vis-r18in-10 | tiny | batch (delta=0.025) | -0.65 / +19.9% | -0.48 [-0.97, -0.02] | 33.3% | R101 67%, MViT-S 23%, MNv3-L 10% | +14.4% | +0.32 [-0.05, +0.69] | -0.85 | +1.91 / +18.9% | no |
| 64 | lat | A-vis-r18in-5 | mnv3s-b1 | batch (delta=0.025) | -0.26 / +6.1% | -0.35 [-0.86, +0.12] | 21.2% | R101 79%, MViT-S 21% | +3.9% | +0.13 [-0.26, +0.52] | -0.51 | +1.63 / +15.6% | no |
| 64 | lat | A-vis-r18in-5 | mnv3s-b2 | batch (delta=0.025) | -0.34 / +3.2% | -0.49 [-1.02, +0.03] | 30.8% | R101 69%, MViT-S 29%, MNv3-L 1% | +2.2% | +0.23 [-0.19, +0.66] | -0.74 | +1.94 / +17.9% | no |
| 64 | lat | A-vis-r18in-5 | r8w2 | batch (delta=0.025) | -0.42 / +12.7% | -0.88 [-1.44, -0.41] | 34.6% | R101 65%, MViT-S 28%, MNv3-L 6% | +12.0% | -0.05 [-0.49, +0.39] | -0.86 | +1.89 / +19.7% | no |
| 64 | lat | A-vis-r18in-5 | tiny | batch (delta=0.025) | -0.43 / +15.0% | -0.59 [-1.15, -0.10] | 34.0% | R101 66%, MViT-S 32%, MNv3-L 2% | +12.4% | +0.22 [-0.22, +0.64] | -0.82 | +1.92 / +19.5% | no |
| 64 | lat | B-class-d0.0 | mnv3s-b1 | batch (t=0.36) | -0.81 / +18.7% | -1.11 [-1.69, -0.53] | 32.7% | R101 67%, EffB0 17%, MNv3-L 14%, MViT-S 1% | +15.8% | -0.10 [-0.62, +0.40] | -1.03 | +1.93 / +18.4% | no |
| 64 | lat | B-class-d0.0 | mnv3s-b2 | batch (t=0.36) | -0.71 / +11.5% | -1.21 [-1.84, -0.68] | 30.8% | R101 69%, MNv3-L 17%, EffB0 13% | +8.6% | -0.23 [-0.73, +0.27] | -0.96 | +1.94 / +17.9% | no |
| 64 | lat | B-class-d0.0 | r8w2 | batch (t=0.37) | -0.79 / +17.4% | -0.93 [-1.41, -0.47] | 33.3% | R101 67%, MNv3-L 24%, EffB0 9% | +17.5% | +0.09 [-0.35, +0.49] | -1.01 | +1.91 / +18.9% | no |
| 64 | lat | B-class-d0.0 | tiny | batch (t=0.37) | -0.58 / +16.0% | -1.02 [-1.54, -0.54] | 25.6% | R101 74%, MNv3-L 13%, EffB0 12% | +13.4% | -0.20 [-0.65, +0.24] | -0.80 | +2.01 / +16.2% | no |
| 64 | lat | B-class-d0.02 | mnv3s-b1 | batch (t=0.43) | -0.48 / +10.6% | -0.64 [-1.14, -0.19] | 21.8% | R101 78%, MNv3-L 18%, MViT-S 4% | +8.8% | -0.04 [-0.50, +0.36] | -0.62 | +1.68 / +15.7% | no |
| 64 | lat | B-class-d0.02 | mnv3s-b2 | batch (t=0.42) | -0.78 / +14.7% | -1.22 [-1.86, -0.65] | 42.3% | R101 58%, MNv3-L 31%, MViT-S 9%, EffB0 2% | +16.1% | +0.00 [-0.47, +0.51] | -1.20 | +1.57 / +20.3% | no |
| 64 | lat | B-class-d0.02 | r8w2 | batch (t=0.44) | -0.83 / +21.8% | -0.84 [-1.35, -0.36] | 31.4% | R101 69%, MNv3-L 22%, MViT-S 7%, EffB0 2% | +15.1% | +0.05 [-0.40, +0.47] | -0.89 | +1.94 / +18.5% | yes |
| 64 | lat | B-class-d0.02 | tiny | batch (t=0.43) | -0.73 / +18.5% | -0.73 [-1.31, -0.24] | 30.1% | R101 70%, MNv3-L 15%, MViT-S 15% | +14.2% | +0.09 [-0.39, +0.55] | -0.80 | +1.92 / +18.0% | no |
| 64 | lat | B-class-d0.05 | mnv3s-b1 | batch (t=0.68) | -0.88 / +26.9% | -1.29 [-1.92, -0.58] | 55.8% | MViT-S 53%, R101 44%, MNv3-L 3% | +21.1% | -0.00 [-0.48, +0.47] | -1.34 | +0.89 / +10.0% | yes |
| 64 | lat | B-class-d0.05 | mnv3s-b2 | batch (t=0.69) | -0.79 / +15.0% | -1.03 [-1.65, -0.43] | 41.7% | R101 58%, MViT-S 37%, MNv3-L 5% | +8.4% | -0.01 [-0.50, +0.45] | -1.02 | +1.63 / +20.7% | no |
| 64 | lat | B-class-d0.05 | mnv3s-full | batch (t=0.68) | -0.77 / +2.1% | -1.16 [-1.80, -0.62] | 55.8% | R101 44%, MViT-S 30%, MNv3-L 26% | +3.0% | +0.33 [-0.11, +0.80] | -1.47 | +0.89 / +10.0% | no |
| 64 | lat | B-class-d0.05 | r8w2 | batch (t=0.68) | -0.89 / +24.4% | -1.09 [-1.66, -0.51] | 47.4% | R101 53%, MViT-S 34%, MNv3-L 13% | +20.0% | +0.12 [-0.38, +0.60] | -1.20 | +1.29 / +17.7% | yes |
| 64 | lat | B-class-d0.05 | tiny | batch (t=0.68) | -0.81 / +24.6% | -1.08 [-1.70, -0.46] | 51.3% | R101 49%, MViT-S 38%, MNv3-L 13% | +23.8% | +0.22 [-0.28, +0.70] | -1.29 | +1.13 / +14.6% | yes |
| 64 | lat | B-stable-d0.0 | r8w2 | batch (t=0.3) | -0.25 / +2.2% | -0.31 [-0.62, -0.06] | 11.5% | R101 88%, MViT-S 8%, MNv3-L 4% | +0.3% | -0.01 [-0.30, +0.23] | -0.30 | +0.35 / +11.9% | no |
| 64 | lat | B-stable-d0.02 | r8w2 | batch (t=0.3) | -0.25 / +2.2% | -0.31 [-0.62, -0.07] | 11.5% | R101 88%, MViT-S 8%, MNv3-L 4% | +0.3% | -0.01 [-0.29, +0.26] | -0.30 | +0.35 / +11.9% | no |
| 64 | lat | B-stable-d0.05 | mnv3s-b1 | batch (t=0.55) | -0.77 / +26.3% | -1.58 [-2.27, -0.93] | 61.5% | MViT-S 60%, R101 38%, MNv3-L 1% | +23.3% | -0.14 [-0.56, +0.29] | -1.47 | +0.70 / +4.9% | yes |
| 64 | lat | B-stable-d0.05 | mnv3s-b2 | batch (t=0.55) | -0.74 / +15.6% | -1.45 [-2.10, -0.76] | 48.7% | R101 51%, MViT-S 46%, MNv3-L 3% | +11.2% | -0.28 [-0.80, +0.19] | -1.17 | +1.29 / +16.7% | no |
| 64 | lat | B-stable-d0.05 | mnv3s-full | batch (t=0.55) | -0.94 / +2.5% | -1.30 [-1.98, -0.67] | 51.9% | R101 48%, MViT-S 33%, MNv3-L 19% | -0.5% | +0.06 [-0.48, +0.60] | -1.34 | +1.09 / +14.0% | no |
| 64 | lat | B-stable-d0.05 | r8w2 | batch (t=0.54) | -0.90 / +23.4% | -1.52 [-2.17, -0.87] | 54.5% | R101 46%, MViT-S 40%, MNv3-L 14% | +23.5% | -0.17 [-0.65, +0.31] | -1.37 | +0.92 / +10.8% | yes |
| 64 | lat | B-stable-d0.05 | tiny | batch (t=0.54) | -0.92 / +30.9% | -1.49 [-2.20, -0.87] | 59.0% | MViT-S 44%, R101 41%, MNv3-L 15% | +28.0% | +0.01 [-0.47, +0.50] | -1.48 | +0.82 / +7.7% | yes |
| 128 | ene | A-semantic3 | mnv3s-b1 | batch (delta=0.025) | -0.29 / +2.7% | -0.03 [-0.19, +0.12] | 6.4% | R101 94%, MViT-S 6% | -2.8% | +0.11 [-0.06, +0.27] | -0.15 | -0.88 / +61.6% | no |
| 128 | ene | A-semantic3 | r8w2 | batch (delta=0.025) | -0.35 / +7.0% | +0.00 [-0.31, +0.31] | 20.5% | R101 79%, MViT-S 21% | +4.9% | +0.45 [+0.15, +0.75] | -0.48 | +1.62 / +58.0% | no |
| 128 | ene | A-semantic3 | tiny | batch (delta=0.025) | -0.46 / +13.2% | -0.16 [-0.56, +0.20] | 28.2% | R101 72%, MViT-S 28% | +12.1% | +0.48 [+0.11, +0.81] | -0.66 | +1.97 / +53.3% | no |
| 128 | ene | A-semantic3 | tiny | sub (delta=0.02) | -0.66 / +9.5% | -1.08 [-1.69, -0.44] | 53.2% | R101 47%, MViT-S 46%, EffB0 4%, R18 3% | +7.3% | +0.19 [-0.17, +0.55] | -1.35 | +0.99 / +25.6% | no |
| 128 | ene | A-semantic7 | mnv3s-b1 | batch (delta=0.025) | -0.39 / +7.1% | -0.69 [-1.12, -0.30] | 24.4% | R101 76%, MViT-S 23%, MNv3-L 1% | +5.9% | -0.10 [-0.52, +0.29] | -0.58 | +1.91 / +55.9% | no |
| 128 | ene | A-semantic7 | mnv3s-b1 | sub (delta=0.03) | -0.46 / +0.2% | -1.06 [-1.75, -0.39] | 55.6% | R101 44%, MNv3-L 39%, MViT-S 13%, Shuf 3% | +1.8% | +0.69 [+0.22, +1.19] | -1.73 | +0.88 / +22.9% | no |
| 128 | ene | A-semantic7 | mnv3s-b2 | batch (delta=0.025) | -0.34 / +0.9% | -0.70 [-1.24, -0.26] | 24.4% | R101 76%, MViT-S 17%, MNv3-L 8% | +0.7% | -0.07 [-0.56, +0.36] | -0.62 | +1.91 / +55.9% | no |
| 128 | ene | A-semantic7 | mnv3s-b2 | sub (delta=0.035) | -0.88 / +7.6% | -1.85 [-2.64, -1.05] | 73.0% | MNv3-L 45%, R101 27%, MViT-S 23%, Shuf 4%, MNv3-S 2% | +5.5% | +0.52 [+0.08, +0.94] | -2.36 | +0.40 / +11.3% | no |
| 128 | ene | A-semantic7 | mnv3s-full | batch (delta=0.025) | -0.61 / +5.5% | -1.15 [-1.79, -0.51] | 38.5% | R101 62%, MViT-S 22%, MNv3-L 17% | +3.4% | -0.12 [-0.66, +0.40] | -1.00 | +1.70 / +43.1% | no |
| 128 | ene | A-semantic7 | r8w2 | batch (delta=0.025) | -0.59 / +21.0% | -0.76 [-1.32, -0.24] | 30.8% | R101 69%, MViT-S 26%, MNv3-L 5% | +11.5% | +0.01 [-0.46, +0.47] | -0.75 | +1.94 / +50.7% | no |
| 128 | ene | A-semantic7 | tiny | batch (delta=0.025) | -0.43 / +16.5% | -0.69 [-1.29, -0.17] | 29.5% | R101 71%, MViT-S 15%, MNv3-L 14% | +17.9% | +0.08 [-0.44, +0.53] | -0.77 | +1.97 / +52.3% | no |
| 128 | ene | A-semantic7 | tiny | sub (delta=0.03) | -0.37 / +0.3% | -1.10 [-1.71, -0.47] | 52.7% | R101 47%, MNv3-L 36%, MViT-S 11%, Shuf 4%, MNv3-S 2% | -2.4% | +0.91 [+0.43, +1.36] | -1.92 | +1.04 / +26.6% | no |
| 128 | ene | A-superclass20 | mnv3s-b1 | batch (delta=0.025) | -0.44 / +7.7% | -0.82 [-1.35, -0.34] | 26.9% | R101 73%, MViT-S 21%, MNv3-L 6% | +8.9% | -0.15 [-0.61, +0.28] | -0.67 | +1.99 / +53.9% | no |
| 128 | ene | A-superclass20 | mnv3s-b2 | batch (delta=0.025) | -0.61 / +7.5% | -0.80 [-1.30, -0.37] | 28.2% | R101 72%, MViT-S 21%, MNv3-L 8% | +2.5% | -0.08 [-0.55, +0.34] | -0.71 | +1.97 / +53.3% | no |
| 128 | ene | A-superclass20 | mnv3s-full | batch (delta=0.025) | -0.71 / +4.9% | -1.09 [-1.79, -0.47] | 38.5% | R101 62%, MNv3-L 21%, MViT-S 18% | +4.8% | -0.08 [-0.66, +0.49] | -1.02 | +1.70 / +43.1% | no |
| 128 | ene | A-superclass20 | r8w2 | batch (delta=0.025) | -0.82 / +25.4% | -0.90 [-1.54, -0.32] | 41.0% | R101 59%, MViT-S 22%, MNv3-L 19% | +21.4% | +0.17 [-0.29, +0.62] | -1.07 | +1.65 / +40.4% | no |
| 128 | ene | A-superclass20 | tiny | batch (delta=0.025) | -0.64 / +20.8% | -0.52 [-1.05, -0.04] | 33.3% | R101 67%, MViT-S 22%, MNv3-L 12% | +18.7% | +0.32 [-0.16, +0.75] | -0.85 | +1.91 / +48.9% | no |
| 128 | ene | A-vis-hand-10 | mnv3s-b1 | batch (delta=0.025) | -0.65 / +19.5% | -0.73 [-1.32, -0.27] | 33.3% | R101 67%, MViT-S 22%, MNv3-L 12% | +13.8% | +0.11 [-0.39, +0.57] | -0.85 | +1.91 / +48.9% | no |
| 128 | ene | A-vis-hand-10 | mnv3s-b1 | sub (delta=0.02) | -0.55 / +19.8% | -0.62 [-1.07, -0.20] | 36.2% | R101 64%, MNv3-L 36% | +19.8% | +0.49 [+0.14, +0.85] | -1.03 | +1.86 / +45.3% | no |
| 128 | ene | A-vis-hand-10 | mnv3s-b2 | batch (delta=0.025) | -0.67 / +13.0% | -0.98 [-1.59, -0.44] | 39.7% | R101 60%, MViT-S 32%, MNv3-L 8% | +7.8% | +0.02 [-0.41, +0.50] | -0.98 | +1.69 / +42.4% | no |
| 128 | ene | A-vis-hand-10 | mnv3s-b2 | sub (delta=0.02) | -0.72 / +12.4% | -0.64 [-1.13, -0.20] | 36.1% | R101 64%, MNv3-L 36% | +12.6% | +0.45 [+0.09, +0.82] | -1.02 | +1.86 / +45.4% | no |
| 128 | ene | A-vis-hand-10 | mnv3s-full | batch (delta=0.025) | -0.67 / +2.0% | -0.82 [-1.36, -0.36] | 41.0% | R101 59%, MViT-S 36%, MNv3-L 5% | +0.4% | +0.15 [-0.31, +0.61] | -0.99 | +1.65 / +40.4% | no |
| 128 | ene | A-vis-hand-10 | mnv3s-full | sub (delta=0.02) | -0.59 / +1.2% | -0.60 [-1.00, -0.21] | 32.7% | R101 67%, MNv3-L 33% | +0.5% | +0.41 [+0.14, +0.68] | -0.92 | +1.93 / +48.5% | no |
| 128 | ene | A-vis-hand-10 | r8w2 | batch (delta=0.025) | -0.49 / +14.2% | -1.05 [-1.70, -0.54] | 34.6% | R101 65%, MViT-S 33%, MNv3-L 1% | +11.9% | -0.20 [-0.71, +0.27] | -0.82 | +1.89 / +46.1% | no |
| 128 | ene | A-vis-hand-10 | r8w2 | sub (delta=0.02) | -0.71 / +12.2% | -0.32 [-0.72, +0.07] | 29.9% | R101 70%, MNv3-L 30% | +12.0% | +0.65 [+0.33, +0.98] | -0.85 | +1.93 / +51.2% | no |
| 128 | ene | A-vis-hand-10 | tiny | batch (delta=0.025) | -0.75 / +27.0% | -0.99 [-1.59, -0.42] | 39.7% | R101 60%, MViT-S 31%, MNv3-L 9% | +20.7% | -0.02 [-0.49, +0.47] | -0.98 | +1.69 / +42.4% | no |
| 128 | ene | A-vis-hand-10 | tiny | sub (delta=0.02) | -0.45 / +22.4% | -0.60 [-1.03, -0.17] | 34.3% | R101 66%, MNv3-L 34% | +22.3% | +0.47 [+0.12, +0.84] | -0.97 | +1.92 / +47.6% | no |
| 128 | ene | A-vis-r18in-10 | mnv3s-b1 | batch (delta=0.025) | -0.38 / +9.4% | -1.00 [-1.54, -0.46] | 30.8% | R101 69%, MViT-S 28%, MNv3-L 3% | +9.3% | -0.30 [-0.78, +0.15] | -0.74 | +1.94 / +50.7% | no |
| 128 | ene | A-vis-r18in-10 | mnv3s-b1 | sub (delta=0.025) | -0.53 / +6.6% | -0.53 [-1.08, +0.10] | 45.6% | R101 54%, MNv3-L 36%, MViT-S 9% | +6.4% | +0.74 [+0.31, +1.14] | -1.27 | +1.38 / +37.2% | no |
| 128 | ene | A-vis-r18in-10 | mnv3s-b2 | batch (delta=0.025) | -0.58 / +7.5% | -0.84 [-1.38, -0.34] | 32.1% | R101 68%, MViT-S 29%, MNv3-L 3% | +2.4% | -0.12 [-0.55, +0.33] | -0.77 | +1.90 / +49.6% | no |
| 128 | ene | A-vis-r18in-10 | mnv3s-full | batch (delta=0.025) | -0.62 / +2.3% | -0.59 [-1.06, -0.12] | 37.2% | R101 63%, MViT-S 23%, MNv3-L 14% | +1.9% | +0.34 [-0.10, +0.77] | -0.95 | +1.78 / +43.5% | no |
| 128 | ene | A-vis-r18in-10 | mnv3s-full | sub (delta=0.04) | -0.48 / +16.0% | -1.94 [-2.69, -1.17] | 78.6% | MNv3-L 62%, R101 21%, MViT-S 17% | +16.9% | +0.26 [-0.20, +0.73] | -2.22 | +0.31 / +7.9% | no |
| 128 | ene | A-vis-r18in-10 | r8w2 | batch (delta=0.025) | -0.71 / +23.4% | -1.07 [-1.76, -0.40] | 43.6% | R101 56%, MViT-S 32%, MNv3-L 12% | +19.7% | -0.01 [-0.52, +0.45] | -1.09 | +1.49 / +40.0% | no |
| 128 | ene | A-vis-r18in-10 | r8w2 | sub (delta=0.03) | -0.80 / +23.7% | -1.20 [-1.83, -0.53] | 59.8% | MNv3-L 50%, R101 40%, MViT-S 10% | +23.7% | +0.45 [+0.02, +0.83] | -1.70 | +0.74 / +21.4% | no |
| 128 | ene | A-vis-r18in-10 | tiny | batch (delta=0.025) | -0.52 / +19.4% | -0.77 [-1.34, -0.20] | 32.1% | R101 68%, MViT-S 27%, MNv3-L 5% | +15.8% | +0.00 [-0.54, +0.48] | -0.78 | +1.90 / +49.6% | no |
| 128 | ene | A-vis-r18in-10 | tiny | sub (delta=0.03) | -0.78 / +27.1% | -1.18 [-1.80, -0.59] | 60.5% | MNv3-L 48%, R101 40%, MViT-S 12% | +26.1% | +0.47 [+0.07, +0.88] | -1.68 | +0.73 / +22.0% | no |
| 128 | ene | A-vis-r18in-5 | mnv3s-b1 | batch (delta=0.025) | -0.33 / +1.9% | -0.24 [-0.55, +0.03] | 12.8% | R101 87%, MViT-S 13% | +0.1% | +0.08 [-0.21, +0.35] | -0.30 | +0.44 / +60.0% | no |
| 128 | ene | A-vis-r18in-5 | mnv3s-b1 | sub (delta=0.025) | -0.45 / +5.2% | -1.11 [-1.76, -0.53] | 46.1% | R101 54%, MNv3-L 35%, MViT-S 11% | +5.4% | +0.12 [-0.29, +0.57] | -1.26 | +1.38 / +36.5% | no |
| 128 | ene | A-vis-r18in-5 | r8w2 | batch (delta=0.025) | -0.47 / +10.2% | -0.66 [-1.15, -0.20] | 28.2% | R101 72%, MViT-S 26%, MNv3-L 3% | +9.4% | +0.00 [-0.50, +0.43] | -0.68 | +1.97 / +53.3% | no |
| 128 | ene | A-vis-r18in-5 | r8w2 | sub (delta=0.025) | -0.36 / +11.8% | -1.08 [-1.72, -0.47] | 50.5% | R101 50%, MNv3-L 42%, MViT-S 8% | +13.3% | +0.28 [-0.11, +0.71] | -1.39 | +1.22 / +29.8% | no |
| 128 | ene | A-vis-r18in-5 | tiny | batch (delta=0.025) | -0.49 / +14.9% | -0.48 [-0.93, -0.09] | 28.2% | R101 72%, MViT-S 27%, MNv3-L 1% | +12.6% | +0.20 [-0.21, +0.55] | -0.67 | +1.97 / +53.3% | no |
| 128 | ene | A-vis-r18in-5 | tiny | sub (delta=0.025) | -0.51 / +14.3% | -0.73 [-1.43, -0.12] | 48.7% | R101 51%, MNv3-L 39%, MViT-S 10% | +13.9% | +0.56 [+0.10, +1.01] | -1.35 | +1.29 / +32.5% | no |
| 128 | ene | B-class-d0.0 | mnv3s-b1 | batch (t=0.36) | -0.48 / +14.5% | -0.40 [-0.79, -0.06] | 19.2% | R101 81%, EffB0 14%, MNv3-L 5% | +8.3% | +0.23 [-0.15, +0.59] | -0.63 | +1.39 / +59.2% | no |
| 128 | ene | B-class-d0.0 | mnv3s-b2 | batch (t=0.36) | -0.75 / +9.5% | -0.80 [-1.23, -0.39] | 30.8% | R101 69%, EffB0 23%, MNv3-L 8% | +9.1% | +0.22 [-0.25, +0.68] | -1.01 | +1.94 / +50.7% | no |
| 128 | ene | B-class-d0.0 | mnv3s-full | batch (t=0.35) | -0.87 / +8.4% | -0.66 [-1.18, -0.18] | 33.3% | R101 67%, MNv3-L 19%, EffB0 12%, MViT-S 3% | +4.7% | +0.37 [-0.10, +0.79] | -1.01 | +1.91 / +48.9% | no |
| 128 | ene | B-class-d0.0 | r8w2 | batch (t=0.36) | -0.88 / +22.4% | -0.76 [-1.31, -0.27] | 38.5% | R101 62%, MNv3-L 21%, EffB0 17%, MViT-S 1% | +24.6% | +0.46 [-0.06, +0.96] | -1.19 | +1.70 / +43.1% | no |
| 128 | ene | B-class-d0.0 | tiny | batch (t=0.36) | -0.89 / +27.8% | -0.72 [-1.22, -0.23] | 32.1% | R101 68%, EffB0 23%, MNv3-L 9% | +22.7% | +0.34 [-0.16, +0.85] | -1.04 | +1.90 / +49.6% | no |
| 128 | ene | B-class-d0.02 | mnv3s-b1 | batch (t=0.42) | -0.76 / +22.0% | -0.58 [-1.11, -0.12] | 28.2% | R101 72%, MNv3-L 22%, MViT-S 6% | +15.1% | +0.20 [-0.27, +0.62] | -0.78 | +1.97 / +53.3% | no |
| 128 | ene | B-class-d0.02 | mnv3s-b2 | batch (t=0.42) | -0.67 / +9.8% | -0.66 [-1.11, -0.25] | 29.5% | R101 71%, MNv3-L 24%, MViT-S 5% | +9.1% | +0.18 [-0.27, +0.61] | -0.83 | +1.97 / +52.3% | no |
| 128 | ene | B-class-d0.02 | mnv3s-full | batch (t=0.43) | -0.85 / +9.1% | -0.62 [-1.14, -0.18] | 32.1% | R101 68%, MNv3-L 23%, MViT-S 9% | +2.8% | +0.21 [-0.26, +0.63] | -0.88 | +1.90 / +49.6% | no |
| 128 | ene | B-class-d0.02 | r8w2 | batch (t=0.44) | -0.74 / +17.4% | -0.36 [-0.79, +0.04] | 20.5% | R101 79%, MNv3-L 13%, MViT-S 5%, EffB0 3% | +10.2% | +0.23 [-0.16, +0.65] | -0.58 | +1.62 / +58.0% | no |
| 128 | ene | B-class-d0.02 | tiny | batch (t=0.42) | -0.94 / +30.3% | -0.96 [-1.51, -0.43] | 43.6% | R101 56%, MViT-S 24%, MNv3-L 18%, EffB0 1% | +26.0% | +0.18 [-0.31, +0.71] | -1.14 | +1.49 / +40.0% | no |
| 128 | ene | B-class-d0.05 | mnv3s-b1 | batch (t=0.69) | -0.47 / +12.5% | -0.60 [-1.01, -0.22] | 25.6% | R101 74%, MViT-S 26% | +6.0% | -0.00 [-0.38, +0.36] | -0.60 | +2.01 / +55.2% | no |
| 128 | ene | B-class-d0.05 | mnv3s-b2 | batch (t=0.69) | -0.71 / +12.2% | -1.12 [-1.68, -0.58] | 42.3% | R101 58%, MViT-S 42% | +6.1% | -0.10 [-0.54, +0.40] | -1.00 | +1.57 / +39.7% | no |
| 128 | ene | B-class-d0.05 | mnv3s-full | batch (t=0.68) | -0.78 / +8.3% | -1.15 [-1.74, -0.56] | 57.7% | R101 42%, MViT-S 40%, MNv3-L 18% | +12.7% | +0.27 [-0.28, +0.81] | -1.46 | +0.85 / +22.5% | no |
| 128 | ene | B-class-d0.05 | r8w2 | batch (t=0.68) | -0.88 / +23.2% | -1.15 [-1.73, -0.57] | 51.3% | R101 49%, MViT-S 40%, MNv3-L 12% | +23.3% | +0.13 [-0.35, +0.64] | -1.27 | +1.13 / +27.8% | no |
| 128 | ene | B-class-d0.05 | tiny | batch (t=0.68) | -0.81 / +26.5% | -1.37 [-2.12, -0.73] | 55.1% | MViT-S 50%, R101 45%, MNv3-L 5% | +26.4% | -0.03 [-0.53, +0.52] | -1.33 | +0.90 / +23.2% | no |
| 128 | ene | B-stable-d0.05 | mnv3s-b1 | batch (t=0.55) | -0.96 / +27.6% | -1.77 [-2.45, -1.08] | 70.5% | MViT-S 71%, R101 29% | +26.6% | -0.12 [-0.54, +0.36] | -1.66 | +0.44 / +13.5% | no |
| 128 | ene | B-stable-d0.05 | mnv3s-b2 | batch (t=0.55) | -0.66 / +14.8% | -1.42 [-2.06, -0.86] | 51.3% | MViT-S 51%, R101 49% | +10.3% | -0.22 [-0.64, +0.31] | -1.21 | +1.13 / +27.8% | no |
| 128 | ene | B-stable-d0.05 | mnv3s-full | batch (t=0.55) | -0.76 / +7.1% | -1.29 [-1.92, -0.69] | 56.4% | MViT-S 47%, R101 44%, MNv3-L 9% | +8.9% | +0.04 [-0.49, +0.56] | -1.38 | +0.89 / +22.8% | no |
| 128 | ene | B-stable-d0.05 | r8w2 | batch (t=0.53) | -1.00 / +29.7% | -1.99 [-2.68, -1.26] | 69.2% | MViT-S 53%, R101 31%, MNv3-L 17% | +33.4% | -0.27 [-0.73, +0.20] | -1.72 | +0.47 / +16.7% | no |
| 128 | ene | B-stable-d0.05 | tiny | batch (t=0.54) | -0.95 / +33.7% | -1.89 [-2.58, -1.23] | 65.4% | MViT-S 58%, R101 35%, MNv3-L 8% | +32.0% | -0.29 [-0.75, +0.19] | -1.58 | +0.59 / +19.2% | no |
| 128 | lat | A-semantic3 | mnv3s-b1 | batch (delta=0.025) | -0.29 / +5.3% | -0.03 [-0.19, +0.12] | 6.4% | R101 94%, MViT-S 6% | -0.2% | +0.11 [-0.05, +0.28] | -0.15 | -0.88 / +51.1% | no |
| 128 | lat | A-semantic3 | mnv3s-b2 | batch (delta=0.025) | -0.39 / +2.1% | -0.03 [-0.31, +0.21] | 12.8% | R101 87%, MViT-S 13% | -2.6% | +0.27 [+0.02, +0.52] | -0.30 | +0.44 / +53.4% | no |
| 128 | lat | A-semantic3 | r8w2 | batch (delta=0.025) | -0.35 / +9.2% | +0.00 [-0.31, +0.33] | 20.5% | R101 79%, MViT-S 21% | +7.1% | +0.45 [+0.13, +0.74] | -0.48 | +1.62 / +55.1% | no |
| 128 | lat | A-semantic3 | tiny | batch (delta=0.025) | -0.46 / +12.4% | -0.16 [-0.57, +0.23] | 28.2% | R101 72%, MViT-S 28% | +11.3% | +0.48 [+0.13, +0.84] | -0.66 | +1.97 / +50.2% | no |
| 128 | lat | A-semantic7 | mnv3s-b1 | batch (delta=0.025) | -0.39 / +9.8% | -0.69 [-1.10, -0.28] | 24.4% | R101 76%, MViT-S 23%, MNv3-L 1% | +8.5% | -0.10 [-0.49, +0.28] | -0.58 | +1.91 / +53.3% | no |
| 128 | lat | A-semantic7 | mnv3s-b2 | batch (delta=0.025) | -0.34 / +5.8% | -0.70 [-1.20, -0.22] | 24.4% | R101 76%, MViT-S 17%, MNv3-L 8% | +5.5% | -0.07 [-0.54, +0.37] | -0.62 | +1.91 / +53.3% | no |
| 128 | lat | A-semantic7 | mnv3s-full | batch (delta=0.025) | -0.61 / +11.5% | -1.15 [-1.86, -0.52] | 38.5% | R101 62%, MViT-S 22%, MNv3-L 17% | +9.4% | -0.12 [-0.68, +0.39] | -1.00 | +1.70 / +40.4% | no |
| 128 | lat | A-semantic7 | r8w2 | batch (delta=0.025) | -0.59 / +23.1% | -0.76 [-1.34, -0.28] | 30.8% | R101 69%, MViT-S 26%, MNv3-L 5% | +13.6% | +0.01 [-0.51, +0.43] | -0.75 | +1.94 / +47.5% | no |
| 128 | lat | A-semantic7 | tiny | batch (delta=0.025) | -0.43 / +15.6% | -0.69 [-1.30, -0.18] | 29.5% | R101 71%, MViT-S 15%, MNv3-L 14% | +16.9% | +0.08 [-0.43, +0.52] | -0.77 | +1.97 / +48.6% | no |
| 128 | lat | A-superclass20 | mnv3s-b1 | batch (delta=0.025) | -0.44 / +10.4% | -0.82 [-1.31, -0.37] | 26.9% | R101 73%, MViT-S 21%, MNv3-L 6% | +11.6% | -0.15 [-0.63, +0.26] | -0.67 | +1.99 / +51.3% | no |
| 128 | lat | A-superclass20 | mnv3s-b2 | batch (delta=0.025) | -0.61 / +12.4% | -0.80 [-1.27, -0.39] | 28.2% | R101 72%, MViT-S 21%, MNv3-L 8% | +7.3% | -0.08 [-0.53, +0.33] | -0.71 | +1.97 / +50.2% | no |
| 128 | lat | A-superclass20 | mnv3s-full | batch (delta=0.025) | -0.71 / +10.8% | -1.09 [-1.76, -0.46] | 38.5% | R101 62%, MNv3-L 21%, MViT-S 18% | +10.8% | -0.08 [-0.63, +0.43] | -1.02 | +1.70 / +40.4% | no |
| 128 | lat | A-superclass20 | r8w2 | batch (delta=0.025) | -0.82 / +27.4% | -0.90 [-1.52, -0.33] | 41.0% | R101 59%, MViT-S 22%, MNv3-L 19% | +23.4% | +0.17 [-0.29, +0.62] | -1.07 | +1.65 / +38.7% | no |
| 128 | lat | A-superclass20 | tiny | batch (delta=0.025) | -0.64 / +19.9% | -0.52 [-1.04, -0.05] | 33.3% | R101 67%, MViT-S 22%, MNv3-L 12% | +17.8% | +0.32 [-0.10, +0.72] | -0.85 | +1.91 / +45.2% | no |
| 128 | lat | A-vis-hand-10 | mnv3s-b1 | batch (delta=0.025) | -0.65 / +22.1% | -0.73 [-1.37, -0.22] | 33.3% | R101 67%, MViT-S 22%, MNv3-L 12% | +16.4% | +0.11 [-0.34, +0.53] | -0.85 | +1.91 / +45.2% | no |
| 128 | lat | A-vis-hand-10 | mnv3s-b1 | sub (delta=0.02) | -0.55 / +14.8% | -0.62 [-1.08, -0.17] | 36.2% | R101 64%, MNv3-L 36% | +14.6% | +0.49 [+0.12, +0.85] | -1.03 | +1.86 / +42.1% | no |
| 128 | lat | A-vis-hand-10 | mnv3s-b2 | batch (delta=0.025) | -0.67 / +17.9% | -0.98 [-1.57, -0.45] | 39.7% | R101 60%, MViT-S 32%, MNv3-L 8% | +12.7% | +0.02 [-0.49, +0.50] | -0.98 | +1.69 / +39.5% | no |
| 128 | lat | A-vis-hand-10 | mnv3s-b2 | sub (delta=0.02) | -0.72 / +10.1% | -0.64 [-1.08, -0.17] | 36.1% | R101 64%, MNv3-L 36% | +9.0% | +0.45 [+0.07, +0.84] | -1.02 | +1.86 / +42.2% | no |
| 128 | lat | A-vis-hand-10 | mnv3s-full | batch (delta=0.025) | -0.67 / +8.1% | -0.82 [-1.34, -0.34] | 41.0% | R101 59%, MViT-S 36%, MNv3-L 5% | +6.5% | +0.15 [-0.33, +0.58] | -0.99 | +1.65 / +38.7% | no |
| 128 | lat | A-vis-hand-10 | mnv3s-full | sub (delta=0.02) | -0.59 / +1.2% | -0.60 [-0.99, -0.22] | 32.7% | R101 67%, MNv3-L 33% | -0.1% | +0.41 [+0.11, +0.72] | -0.92 | +1.93 / +45.7% | no |
| 128 | lat | A-vis-hand-10 | r8w2 | batch (delta=0.025) | -0.49 / +16.4% | -1.05 [-1.69, -0.50] | 34.6% | R101 65%, MViT-S 33%, MNv3-L 1% | +14.1% | -0.20 [-0.68, +0.24] | -0.82 | +1.89 / +43.7% | no |
| 128 | lat | A-vis-hand-10 | r8w2 | sub (delta=0.02) | -0.71 / +6.6% | -0.32 [-0.73, +0.07] | 29.9% | R101 70%, MNv3-L 30% | +7.7% | +0.65 [+0.30, +0.97] | -0.85 | +1.93 / +48.0% | no |
| 128 | lat | A-vis-hand-10 | tiny | batch (delta=0.025) | -0.75 / +26.2% | -0.99 [-1.57, -0.45] | 39.7% | R101 60%, MViT-S 31%, MNv3-L 9% | +19.9% | -0.02 [-0.53, +0.42] | -0.98 | +1.69 / +39.5% | no |
| 128 | lat | A-vis-hand-10 | tiny | sub (delta=0.02) | -0.45 / +13.5% | -0.60 [-1.04, -0.13] | 34.3% | R101 66%, MNv3-L 34% | +15.6% | +0.47 [+0.13, +0.83] | -0.97 | +1.92 / +44.1% | no |
| 128 | lat | A-vis-r18in-10 | mnv3s-b1 | batch (delta=0.025) | -0.38 / +12.0% | -1.00 [-1.57, -0.50] | 30.8% | R101 69%, MViT-S 28%, MNv3-L 3% | +12.0% | -0.30 [-0.79, +0.15] | -0.74 | +1.94 / +47.5% | no |
| 128 | lat | A-vis-r18in-10 | mnv3s-b1 | sub (delta=0.025) | -0.53 / +1.7% | -0.53 [-1.11, +0.04] | 45.6% | R101 54%, MNv3-L 36%, MViT-S 9% | +1.0% | +0.74 [+0.33, +1.17] | -1.27 | +1.38 / +35.1% | no |
| 128 | lat | A-vis-r18in-10 | mnv3s-b2 | batch (delta=0.025) | -0.58 / +12.4% | -0.84 [-1.35, -0.31] | 32.1% | R101 68%, MViT-S 29%, MNv3-L 3% | +7.3% | -0.12 [-0.61, +0.33] | -0.77 | +1.90 / +46.3% | no |
| 128 | lat | A-vis-r18in-10 | mnv3s-full | batch (delta=0.025) | -0.62 / +8.3% | -0.59 [-1.11, -0.11] | 37.2% | R101 63%, MViT-S 23%, MNv3-L 14% | +7.9% | +0.34 [-0.12, +0.76] | -0.95 | +1.78 / +41.5% | no |
| 128 | lat | A-vis-r18in-10 | mnv3s-full | sub (delta=0.04) | -0.48 / +11.7% | -1.94 [-2.75, -1.17] | 78.6% | MNv3-L 62%, R101 21%, MViT-S 17% | +14.0% | +0.26 [-0.18, +0.75] | -2.22 | +0.31 / +3.6% | no |
| 128 | lat | A-vis-r18in-10 | r8w2 | batch (delta=0.025) | -0.71 / +25.5% | -1.07 [-1.74, -0.45] | 43.6% | R101 56%, MViT-S 32%, MNv3-L 12% | +21.9% | -0.01 [-0.49, +0.49] | -1.09 | +1.49 / +36.1% | no |
| 128 | lat | A-vis-r18in-10 | r8w2 | sub (delta=0.03) | -0.80 / +17.1% | -1.20 [-1.90, -0.52] | 59.8% | MNv3-L 50%, R101 40%, MViT-S 10% | +16.8% | +0.45 [+0.00, +0.86] | -1.70 | +0.74 / +20.3% | no |
| 128 | lat | A-vis-r18in-10 | tiny | batch (delta=0.025) | -0.52 / +18.6% | -0.77 [-1.35, -0.23] | 32.1% | R101 68%, MViT-S 27%, MNv3-L 5% | +14.9% | +0.00 [-0.53, +0.48] | -0.78 | +1.90 / +46.3% | no |
| 128 | lat | A-vis-r18in-10 | tiny | sub (delta=0.03) | -0.78 / +18.4% | -1.18 [-1.82, -0.53] | 60.5% | MNv3-L 48%, R101 40%, MViT-S 12% | +16.7% | +0.47 [+0.09, +0.87] | -1.68 | +0.73 / +19.5% | no |
| 128 | lat | A-vis-r18in-5 | mnv3s-b1 | batch (delta=0.025) | -0.33 / +4.5% | -0.24 [-0.57, +0.03] | 12.8% | R101 87%, MViT-S 13% | +2.7% | +0.08 [-0.24, +0.36] | -0.30 | +0.44 / +53.4% | no |
| 128 | lat | A-vis-r18in-5 | mnv3s-b1 | sub (delta=0.025) | -0.45 / +1.7% | -1.11 [-1.74, -0.53] | 46.1% | R101 54%, MNv3-L 35%, MViT-S 11% | +1.9% | +0.12 [-0.31, +0.55] | -1.26 | +1.38 / +34.8% | no |
| 128 | lat | A-vis-r18in-5 | mnv3s-b2 | batch (delta=0.025) | -0.40 / +4.8% | -0.51 [-0.99, -0.07] | 23.1% | R101 77%, MViT-S 23% | +2.2% | +0.01 [-0.40, +0.44] | -0.54 | +1.87 / +54.0% | no |
| 128 | lat | A-vis-r18in-5 | r8w2 | batch (delta=0.025) | -0.47 / +12.4% | -0.66 [-1.15, -0.17] | 28.2% | R101 72%, MViT-S 26%, MNv3-L 3% | +11.5% | +0.00 [-0.46, +0.44] | -0.68 | +1.97 / +50.2% | no |
| 128 | lat | A-vis-r18in-5 | r8w2 | sub (delta=0.025) | -0.36 / +4.7% | -1.08 [-1.71, -0.44] | 50.5% | R101 50%, MNv3-L 42%, MViT-S 8% | +5.7% | +0.28 [-0.09, +0.67] | -1.39 | +1.22 / +30.0% | no |
| 128 | lat | A-vis-r18in-5 | tiny | batch (delta=0.025) | -0.49 / +14.1% | -0.48 [-0.95, -0.08] | 28.2% | R101 72%, MViT-S 27%, MNv3-L 1% | +11.8% | +0.20 [-0.20, +0.59] | -0.67 | +1.97 / +50.2% | no |
| 128 | lat | A-vis-r18in-5 | tiny | sub (delta=0.025) | -0.51 / +5.6% | -0.73 [-1.38, -0.10] | 48.7% | R101 51%, MNv3-L 39%, MViT-S 10% | +4.9% | +0.56 [+0.06, +1.04] | -1.35 | +1.29 / +32.2% | no |
| 128 | lat | B-class-d0.0 | mnv3s-b1 | batch (t=0.36) | -0.48 / +17.3% | -0.40 [-0.81, -0.03] | 19.2% | R101 81%, EffB0 14%, MNv3-L 5% | +11.0% | +0.23 [-0.12, +0.58] | -0.63 | +1.39 / +55.8% | no |
| 128 | lat | B-class-d0.0 | mnv3s-b2 | batch (t=0.36) | -0.75 / +14.6% | -0.80 [-1.28, -0.40] | 30.8% | R101 69%, EffB0 23%, MNv3-L 8% | +14.2% | +0.22 [-0.26, +0.66] | -1.01 | +1.94 / +47.5% | no |
| 128 | lat | B-class-d0.0 | mnv3s-full | batch (t=0.35) | -0.87 / +14.5% | -0.66 [-1.14, -0.22] | 33.3% | R101 67%, MNv3-L 19%, EffB0 12%, MViT-S 3% | +10.8% | +0.37 [-0.11, +0.83] | -1.01 | +1.91 / +45.2% | no |
| 128 | lat | B-class-d0.0 | r8w2 | batch (t=0.36) | -0.88 / +24.6% | -0.76 [-1.36, -0.23] | 38.5% | R101 62%, MNv3-L 21%, EffB0 17%, MViT-S 1% | +26.8% | +0.46 [-0.06, +0.97] | -1.19 | +1.70 / +40.4% | no |
| 128 | lat | B-class-d0.0 | tiny | batch (t=0.36) | -0.89 / +27.2% | -0.72 [-1.20, -0.27] | 32.1% | R101 68%, EffB0 23%, MNv3-L 9% | +22.0% | +0.34 [-0.18, +0.82] | -1.04 | +1.90 / +46.3% | no |
| 128 | lat | B-class-d0.02 | mnv3s-b1 | batch (t=0.42) | -0.76 / +24.5% | -0.58 [-1.11, -0.14] | 28.2% | R101 72%, MNv3-L 22%, MViT-S 6% | +17.6% | +0.20 [-0.26, +0.65] | -0.78 | +1.97 / +50.2% | no |
| 128 | lat | B-class-d0.02 | mnv3s-b2 | batch (t=0.42) | -0.67 / +14.4% | -0.66 [-1.12, -0.24] | 29.5% | R101 71%, MNv3-L 24%, MViT-S 5% | +13.8% | +0.18 [-0.22, +0.60] | -0.83 | +1.97 / +48.6% | no |
| 128 | lat | B-class-d0.02 | mnv3s-full | batch (t=0.43) | -0.85 / +14.9% | -0.62 [-1.15, -0.17] | 32.1% | R101 68%, MNv3-L 23%, MViT-S 9% | +8.7% | +0.21 [-0.27, +0.68] | -0.88 | +1.90 / +46.3% | no |
| 128 | lat | B-class-d0.02 | r8w2 | batch (t=0.44) | -0.74 / +19.4% | -0.36 [-0.85, +0.07] | 20.5% | R101 79%, MNv3-L 13%, MViT-S 5%, EffB0 3% | +12.3% | +0.23 [-0.24, +0.63] | -0.58 | +1.62 / +55.1% | no |
| 128 | lat | B-class-d0.02 | tiny | batch (t=0.42) | -0.94 / +29.4% | -0.96 [-1.53, -0.45] | 43.6% | R101 56%, MViT-S 24%, MNv3-L 18%, EffB0 1% | +25.2% | +0.18 [-0.32, +0.71] | -1.14 | +1.49 / +36.1% | no |
| 128 | lat | B-class-d0.05 | mnv3s-b1 | batch (t=0.69) | -0.47 / +15.2% | -0.60 [-1.03, -0.22] | 25.6% | R101 74%, MViT-S 26% | +8.7% | -0.00 [-0.37, +0.37] | -0.60 | +2.01 / +52.2% | no |
| 128 | lat | B-class-d0.05 | mnv3s-b2 | batch (t=0.69) | -0.71 / +17.2% | -1.12 [-1.67, -0.56] | 42.3% | R101 58%, MViT-S 42% | +11.1% | -0.10 [-0.58, +0.39] | -1.00 | +1.57 / +37.5% | no |
| 128 | lat | B-class-d0.05 | mnv3s-full | batch (t=0.68) | -0.78 / +14.4% | -1.15 [-1.76, -0.59] | 57.7% | R101 42%, MViT-S 40%, MNv3-L 18% | +18.8% | +0.27 [-0.29, +0.82] | -1.46 | +0.85 / +22.5% | no |
| 128 | lat | B-class-d0.05 | r8w2 | batch (t=0.68) | -0.88 / +25.4% | -1.15 [-1.70, -0.61] | 51.3% | R101 49%, MViT-S 40%, MNv3-L 12% | +25.4% | +0.13 [-0.36, +0.64] | -1.27 | +1.13 / +29.1% | no |
| 128 | lat | B-class-d0.05 | tiny | batch (t=0.68) | -0.81 / +25.8% | -1.37 [-2.10, -0.70] | 55.1% | MViT-S 50%, R101 45%, MNv3-L 5% | +25.6% | -0.03 [-0.51, +0.50] | -1.33 | +0.90 / +24.4% | no |
| 128 | lat | B-stable-d0.0 | r8w2 | batch (t=0.3) | -0.09 / +0.6% | -0.11 [-0.30, +0.04] | 5.1% | R101 95%, MViT-S 5% | -0.1% | +0.01 [-0.18, +0.17] | -0.12 | -1.33 / +50.8% | no |
| 128 | lat | B-stable-d0.02 | r8w2 | batch (t=0.3) | -0.09 / +0.6% | -0.11 [-0.32, +0.04] | 5.1% | R101 95%, MViT-S 5% | -0.1% | +0.01 [-0.18, +0.16] | -0.12 | -1.33 / +50.8% | no |
| 128 | lat | B-stable-d0.05 | mnv3s-b1 | batch (t=0.55) | -0.96 / +30.5% | -1.77 [-2.48, -1.08] | 70.5% | MViT-S 71%, R101 29% | +29.5% | -0.12 [-0.54, +0.36] | -1.66 | +0.44 / +11.4% | no |
| 128 | lat | B-stable-d0.05 | mnv3s-b2 | batch (t=0.55) | -0.66 / +19.8% | -1.42 [-2.06, -0.79] | 51.3% | MViT-S 51%, R101 49% | +15.3% | -0.22 [-0.66, +0.27] | -1.21 | +1.13 / +29.1% | no |
| 128 | lat | B-stable-d0.05 | mnv3s-full | batch (t=0.55) | -0.76 / +13.2% | -1.29 [-1.88, -0.73] | 56.4% | MViT-S 47%, R101 44%, MNv3-L 9% | +15.0% | +0.04 [-0.49, +0.56] | -1.38 | +0.89 / +23.3% | no |
| 128 | lat | B-stable-d0.05 | r8w2 | batch (t=0.53) | -1.00 / +32.0% | -1.99 [-2.72, -1.34] | 69.2% | MViT-S 53%, R101 31%, MNv3-L 17% | +35.6% | -0.27 [-0.72, +0.20] | -1.72 | +0.47 / +12.4% | no |
| 128 | lat | B-stable-d0.05 | tiny | batch (t=0.54) | -0.95 / +33.0% | -1.89 [-2.64, -1.23] | 65.4% | MViT-S 58%, R101 35%, MNv3-L 8% | +31.3% | -0.29 [-0.72, +0.22] | -1.58 | +0.59 / +15.4% | no |

Routed locks: 371 of 1320 (grouping x backbone x family x B x objective); the rest fell back to a fixed classifier. Forced arms (cheapest routed setting in budget, evaluated although a fixed model won) are in routers/test/test_rows.json.
