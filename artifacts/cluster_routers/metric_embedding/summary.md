# Model-response metric-embedding router, 9-model bank (PC, RTX 2060)

## Summary

Verdict: the metric loss makes the embedding track the fingerprint distance a little better, but that does not turn into a
better router. No metric lock beats the plain correctness head (alpha = 0) in a way that matters, and routed locks do not
beat a random mix of the same choices by a margin that survives the cascade comparison. Still not a usable win.

- Bank and protocol: R18, R34, R50, R101, MNv3-S, MNv3-L, EffB0, ShuffleNetV2 and MobileViT-S, reference R101. MobileViT-S cost is
  an ESTIMATE (R101 cost x PC latency ratio); the other eight are the measured PC cost table. Fresh run: nothing taken
  from the bank12 screen. Frozen ResNet8x2 / TinyCNN pre40k features; the CNN backbones are NOT fine-tuned, only the MLP trunk
  (32-d embedding z) and the 9-output correctness head are trained on the saved features, dev 8k, 15% holdout, seed 42
  for the locks. Router cost included (existing timed ResNet8x2 / TinyCNN first stage, B1-B128; the 32-d trunk adds
  negligible cost and was not re-timed).
- (1) Embedding vs fingerprint (calibration 2k, 3 seeds). Pearson r between embedding distance and fingerprint distance
  is 0.05 for the ResNet8x2 control (alpha = 0), 0.20 for the pair-regression loss at alpha = 1, 0.22 for triplet, 0.27-0.29
  for supervised contrastive. TinyCNN: -0.07 (control) to 0.13 (supcon). So the metric loss does shape z, but absolute r stays
  low. The control head's own output distance (mean |p_i - p_j|) correlates 0.24 on ResNet8x2, so only the supcon embeddings
  (0.27-0.29) are better than the plain head's output; reg/trip embeddings are not. Correctness quality is best for the control: mean AUROC 0.750 / Brier 0.139 (ResNet8x2); the metric
  heads lose 0-3 AUROC points (reg alpha = 1: 0.721). Fingerprint-cluster accuracy (K = 8): the head output predicts the cluster below the majority rate (54.8%) for every
  head (control 44.6%); 25-NN in embedding space is within 1 pp of the majority rate for every head. The embedding does not
  predict the fingerprint cluster better than the plain head. The cost-weighted
  distance weights came out close to 1 (0.81-1.14), so reg-cost is practically identical to reg-plain.
- (2) Locks (test 10k follow-up, seen before). 115 of 396 head locks routed (control 17 of 44, metric heads 98 of 352);
  Routed locks of the metric heads miss
  the 1 pp budget on test in 42 of 98 (control: 6 of 17) and have an image-bootstrap CI that lies fully below -1 pp in 14
  (control: 1). Mean lift over a random mix of the same choices: +0.19 pp for the metric heads, +0.18 pp for the control. Lift
  over the difficulty-matched shuffle has a CI above 0 in 22 of 98 metric locks (control 4 of 17) and below 0 in none.
  Where a metric lock stays within 1 pp and shows lift (for example TinyCNN reg-plain a0.1, B128 energy, per-image: -0.88 pp,
  +22.9% predicted saving, 55% leaving R101, shuffle-added +0.72 [+0.43, +1.29]), the MNv3-L->R101 cascade at the same share
  leaving R101 saves the same (+22.9%) and is +0.88 pp more accurate than R101. Across all routed locks the matched cascade is more
  accurate than the router in 84 of 97 and saves more in 42 of 97. The cascade lock itself falls back at B8-B32
  latency and B32 energy and misses 1 pp on test at B1/B8/B16/B128 energy (escalate = 0.05).
- (3) Fallbacks: 281 of 396 head locks (71%) fell back to fixed R101 (control 27 of 44 = 61%; metric heads 254 of 352 =
  72%). Reg alpha = 1 on ResNet8x2 routes only 1 of 22 locks. B8 and B16 latency locks fall back for every head group. Fallbacks are reported as fallbacks, not as routing wins.
- Fixed reference (test 10k acc / gap vs R101): R101 84.39; MobileViT-S 82.02 (-2.37); MNv3-L 81.47 (-2.92); R50 81.33
  (-3.06); EffB0 80.98 (-3.41); R34 80.20 (-4.19); R18 79.60 (-4.79); ShuffleNetV2 75.77 (-8.62); MNv3-S 71.25 (-13.14).
- Caveats: one seed for the locks (diagnostics use 3); MobileViT-S timing is estimated; PC timings of router arms are
  cost-table predictions, not a measured serving loop; the test set has been seen before, so everything after the locks is a
  follow-up comparison, not a blind test.
