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

## Setup

- Bank (9): R18, R34, R50, R101, MNv3-S, MNv3-L, EffB0, ShuffleNetV2 (HPC 128 px checkpoints) + MobileViT-S. Reference/fallback R101. MobileViT-S cost is an ESTIMATE (R101 cost x PC latency ratio, vit_cost_ratio.json); the trained MobileViT-S is not on this PC, so no router arm was timed with it. Costs of the other eight are the measured PC cost table.
- Fingerprint v(x) = [correct_m(x)] over the 9 models; d_ij = weighted mean |y_m(i) - y_m(j)|. Cost-weighted variant: w_m = rescue rate of m over R101 (P(m right, R101 wrong) on dev 8k) scaled to mean 1 over the eight non-reference models, w_R101 = 1. The weights came out close to 1 (R18 1.00, R34 1.01, R50 1.03, R101 1.00, MNv3-S 0.81, MNv3-L 1.10, EffB0 1.07, Shuf 0.84, MViT-S 1.14), so reg-cost is nearly identical to reg-plain.
- Backbones are NOT fine-tuned. Frozen ResNet8x2 (128-d) / TinyCNN pre40k (48-d) saved features + max softmax -> trained MLP trunk (-> 128 -> 32-d embedding z) -> linear head (9 correctness logits). Only trunk and head are trained (dev 8k, 15% holdout, early stopping on the total loss, seed 42 for the locks; seeds 42-44 for the diagnostics). alpha = 0 is the control with the identical architecture.
- L = BCE(9 correctness logits) + alpha * L_metric, alpha 0.1 / 1. L_metric: reg (squared error of pair distance vs d_ij, plain or cost-weighted), trip (triplet, positive = identical fingerprint, negative = different fingerprint, margin d_an), supcon (supervised contrastive on normalised z, label = fingerprint pattern, T = 0.1).
- Policy as the direct correctness router: S = p_m - p_R101 + 1, threshold 1 - delta (delta 0..0.30); per image (sub-batches per model) or one model per request (batch family, B >= 8). Lock on calibration 2k (30 request draws per B): cheapest setting within 1 pp of R101; fixed models and the MNv3-L->R101 cascade family compete; a fixed winner is a fallback. Router cost = the timed ResNet8x2 / TinyCNN first stage (router_cost.json, B1-B128); the 32-d trunk adds negligible cost, not re-timed. The test 10k is a follow-up (seen before), evaluated only after calibration/lock.json existed (sha-checked).

## Fixed models (reference)

| model | calibration 2k acc | test 10k acc | test gap vs R101 |
|---|---|---|---|
| R18 | 79.60 | 79.60 | -4.79 |
| R34 | 81.60 | 80.20 | -4.19 |
| R50 | 80.65 | 81.33 | -3.06 |
| R101 | 84.45 | 84.39 | +0.00 |
| MNv3-S | 70.35 | 71.25 | -13.14 |
| MNv3-L | 81.75 | 81.47 | -2.92 |
| EffB0 | 82.00 | 80.98 | -3.41 |
| Shuf | 75.45 | 75.77 | -8.62 |
| MViT-S | 83.15 | 82.02 | -2.37 |

## 1. Does the embedding predict the fingerprint better than the plain head? (calibration 2k)

r_z = Pearson r between embedding distance ||z_i - z_j|| (normalised z for supcon) and fingerprint distance on 200k random calibration pairs (plain d / cost-weighted d); r_p = same for the policy head's own output, mean|p_i - p_j|. Brier / AUROC averaged over the 9 models. Cluster acc = k-means (K=8) cluster of the true calibration fingerprint predicted from the head output (nearest centroid) / from the embedding (25-NN over dev embeddings); majority rate in brackets. Mean over seeds 42-44 [min, max of r_z plain].

| backbone | head | r_z plain | r_z cost | r_p plain | Brier | AUROC | cluster acc, head | cluster acc, 25-NN z |
|---|---|---|---|---|---|---|---|---|
| r8w2 | M-ctrl | 0.047 [0.042, 0.051] | 0.043 | 0.242 | 0.1394 | 0.750 | 44.6 (54.8) | 55.2 |
| r8w2 | M-reg-plain-a0.1 | 0.130 [0.120, 0.144] | 0.127 | 0.189 | 0.1458 | 0.731 | 33.0 (54.8) | 54.5 |
| r8w2 | M-reg-plain-a1 | 0.197 [0.182, 0.206] | 0.194 | 0.197 | 0.1509 | 0.721 | 13.4 (54.8) | 55.3 |
| r8w2 | M-reg-cost-a0.1 | 0.130 [0.120, 0.144] | 0.127 | 0.189 | 0.1458 | 0.730 | 32.9 (54.8) | 54.4 |
| r8w2 | M-reg-cost-a1 | 0.195 [0.179, 0.206] | 0.192 | 0.196 | 0.1508 | 0.719 | 13.4 (54.8) | 55.5 |
| r8w2 | M-trip-a0.1 | 0.123 [0.119, 0.126] | 0.119 | 0.244 | 0.1397 | 0.747 | 44.1 (54.8) | 54.8 |
| r8w2 | M-trip-a1 | 0.223 [0.205, 0.244] | 0.220 | 0.242 | 0.1410 | 0.740 | 41.5 (54.8) | 55.1 |
| r8w2 | M-supcon-a0.1 | 0.286 [0.271, 0.299] | 0.284 | 0.215 | 0.1396 | 0.748 | 43.7 (54.8) | 55.0 |
| r8w2 | M-supcon-a1 | 0.271 [0.267, 0.277] | 0.268 | 0.195 | 0.1409 | 0.742 | 40.9 (54.8) | 55.4 |
| tiny | M-ctrl | -0.072 [-0.077, -0.068] | -0.072 | 0.012 | 0.1519 | 0.647 | 25.8 (54.8) | 53.8 |
| tiny | M-reg-plain-a0.1 | 0.004 [-0.007, 0.019] | 0.002 | 0.036 | 0.1544 | 0.635 | 18.9 (54.8) | 53.6 |
| tiny | M-reg-plain-a1 | 0.072 [0.056, 0.086] | 0.070 | 0.044 | 0.1564 | 0.620 | 6.0 (54.8) | 54.3 |
| tiny | M-reg-cost-a0.1 | 0.003 [-0.008, 0.019] | 0.001 | 0.034 | 0.1545 | 0.635 | 18.9 (54.8) | 53.2 |
| tiny | M-reg-cost-a1 | 0.071 [0.055, 0.086] | 0.069 | 0.043 | 0.1565 | 0.620 | 6.0 (54.8) | 54.4 |
| tiny | M-trip-a0.1 | 0.036 [0.033, 0.039] | 0.035 | 0.045 | 0.1523 | 0.646 | 24.7 (54.8) | 54.2 |
| tiny | M-trip-a1 | 0.120 [0.112, 0.135] | 0.119 | 0.069 | 0.1536 | 0.632 | 24.6 (54.8) | 54.3 |
| tiny | M-supcon-a0.1 | 0.128 [0.118, 0.134] | 0.127 | 0.005 | 0.1520 | 0.647 | 25.7 (54.8) | 54.6 |
| tiny | M-supcon-a1 | 0.131 [0.118, 0.143] | 0.130 | -0.003 | 0.1527 | 0.641 | 24.6 (54.8) | 54.4 |

Per-model calibration AUROC, r8w2, seed 42:

| head | R18 | R34 | R50 | R101 | MNv3-S | MNv3-L | EffB0 | Shuf | MViT-S |
|---|---|---|---|---|---|---|---|---|---|
| M-ctrl | 0.757 | 0.750 | 0.746 | 0.714 | 0.781 | 0.736 | 0.746 | 0.761 | 0.744 |
| M-reg-plain-a0.1 | 0.748 | 0.735 | 0.728 | 0.705 | 0.773 | 0.726 | 0.737 | 0.759 | 0.744 |
| M-reg-plain-a1 | 0.727 | 0.707 | 0.707 | 0.684 | 0.755 | 0.712 | 0.717 | 0.747 | 0.715 |
| M-reg-cost-a0.1 | 0.746 | 0.733 | 0.728 | 0.704 | 0.772 | 0.725 | 0.735 | 0.758 | 0.742 |
| M-reg-cost-a1 | 0.726 | 0.705 | 0.706 | 0.685 | 0.754 | 0.711 | 0.715 | 0.744 | 0.715 |
| M-trip-a0.1 | 0.759 | 0.749 | 0.744 | 0.715 | 0.778 | 0.731 | 0.743 | 0.759 | 0.745 |
| M-trip-a1 | 0.752 | 0.742 | 0.737 | 0.705 | 0.774 | 0.730 | 0.740 | 0.758 | 0.740 |
| M-supcon-a0.1 | 0.755 | 0.749 | 0.748 | 0.714 | 0.780 | 0.742 | 0.741 | 0.760 | 0.745 |
| M-supcon-a1 | 0.751 | 0.745 | 0.743 | 0.709 | 0.775 | 0.740 | 0.738 | 0.759 | 0.741 |

Per-model calibration AUROC, tiny, seed 42:

| head | R18 | R34 | R50 | R101 | MNv3-S | MNv3-L | EffB0 | Shuf | MViT-S |
|---|---|---|---|---|---|---|---|---|---|
| M-ctrl | 0.657 | 0.643 | 0.647 | 0.615 | 0.667 | 0.645 | 0.638 | 0.650 | 0.644 |
| M-reg-plain-a0.1 | 0.653 | 0.640 | 0.650 | 0.603 | 0.652 | 0.635 | 0.628 | 0.642 | 0.616 |
| M-reg-plain-a1 | 0.645 | 0.618 | 0.634 | 0.604 | 0.638 | 0.612 | 0.614 | 0.614 | 0.603 |
| M-reg-cost-a0.1 | 0.653 | 0.638 | 0.649 | 0.603 | 0.651 | 0.635 | 0.627 | 0.642 | 0.617 |
| M-reg-cost-a1 | 0.645 | 0.617 | 0.633 | 0.604 | 0.638 | 0.611 | 0.615 | 0.613 | 0.602 |
| M-trip-a0.1 | 0.668 | 0.636 | 0.651 | 0.614 | 0.668 | 0.640 | 0.634 | 0.654 | 0.635 |
| M-trip-a1 | 0.655 | 0.625 | 0.645 | 0.613 | 0.650 | 0.619 | 0.624 | 0.633 | 0.627 |
| M-supcon-a0.1 | 0.663 | 0.645 | 0.651 | 0.616 | 0.672 | 0.647 | 0.642 | 0.653 | 0.645 |
| M-supcon-a1 | 0.649 | 0.641 | 0.649 | 0.611 | 0.658 | 0.640 | 0.637 | 0.646 | 0.640 |

Per-model calibration Brier, r8w2, seed 42:

| head | R18 | R34 | R50 | R101 | MNv3-S | MNv3-L | EffB0 | Shuf | MViT-S |
|---|---|---|---|---|---|---|---|---|---|
| M-ctrl | 0.1407 | 0.1335 | 0.1397 | 0.1229 | 0.1678 | 0.1344 | 0.1312 | 0.1572 | 0.1270 |
| M-reg-plain-a0.1 | 0.1488 | 0.1379 | 0.1456 | 0.1242 | 0.1838 | 0.1400 | 0.1366 | 0.1653 | 0.1294 |
| M-reg-plain-a1 | 0.1541 | 0.1428 | 0.1500 | 0.1266 | 0.1953 | 0.1433 | 0.1408 | 0.1737 | 0.1339 |
| M-reg-cost-a0.1 | 0.1489 | 0.1380 | 0.1457 | 0.1243 | 0.1840 | 0.1400 | 0.1368 | 0.1654 | 0.1295 |
| M-reg-cost-a1 | 0.1542 | 0.1430 | 0.1501 | 0.1266 | 0.1957 | 0.1434 | 0.1409 | 0.1740 | 0.1339 |
| M-trip-a0.1 | 0.1404 | 0.1331 | 0.1396 | 0.1225 | 0.1689 | 0.1350 | 0.1319 | 0.1580 | 0.1259 |
| M-trip-a1 | 0.1416 | 0.1346 | 0.1406 | 0.1228 | 0.1715 | 0.1348 | 0.1324 | 0.1583 | 0.1257 |
| M-supcon-a0.1 | 0.1423 | 0.1332 | 0.1387 | 0.1226 | 0.1697 | 0.1343 | 0.1321 | 0.1579 | 0.1254 |
| M-supcon-a1 | 0.1421 | 0.1336 | 0.1395 | 0.1224 | 0.1716 | 0.1339 | 0.1324 | 0.1597 | 0.1261 |

Per-model calibration Brier, tiny, seed 42:

| head | R18 | R34 | R50 | R101 | MNv3-S | MNv3-L | EffB0 | Shuf | MViT-S |
|---|---|---|---|---|---|---|---|---|---|
| M-ctrl | 0.1545 | 0.1450 | 0.1497 | 0.1289 | 0.1943 | 0.1436 | 0.1426 | 0.1759 | 0.1351 |
| M-reg-plain-a0.1 | 0.1568 | 0.1453 | 0.1515 | 0.1297 | 0.1998 | 0.1453 | 0.1437 | 0.1783 | 0.1371 |
| M-reg-plain-a1 | 0.1587 | 0.1474 | 0.1532 | 0.1297 | 0.2040 | 0.1470 | 0.1452 | 0.1820 | 0.1382 |
| M-reg-cost-a0.1 | 0.1568 | 0.1454 | 0.1516 | 0.1296 | 0.1999 | 0.1453 | 0.1438 | 0.1784 | 0.1371 |
| M-reg-cost-a1 | 0.1588 | 0.1475 | 0.1532 | 0.1297 | 0.2041 | 0.1470 | 0.1452 | 0.1821 | 0.1382 |
| M-trip-a0.1 | 0.1539 | 0.1466 | 0.1498 | 0.1291 | 0.1940 | 0.1444 | 0.1434 | 0.1752 | 0.1363 |
| M-trip-a1 | 0.1547 | 0.1466 | 0.1501 | 0.1289 | 0.1969 | 0.1459 | 0.1438 | 0.1777 | 0.1364 |
| M-supcon-a0.1 | 0.1540 | 0.1449 | 0.1493 | 0.1288 | 0.1934 | 0.1434 | 0.1423 | 0.1754 | 0.1350 |
| M-supcon-a1 | 0.1553 | 0.1450 | 0.1495 | 0.1290 | 0.1958 | 0.1439 | 0.1427 | 0.1765 | 0.1353 |

## 2. Locks: routed or fallback, and test follow-up

Per head: locks = (B x objective) x family (per image: 12; one model per request: 10). 'Routed' = a routed setting was the cheapest within the 1 pp calibration budget, ahead of every fixed model; the rest are FALLBACKS to a fixed classifier. The cascade lock is a separate competitor (table below; 'cheaper' flags routed locks that beat it on calibration). Test numbers are over routed locks only.

| backbone | head | locks | routed | fallback | routed missing 1 pp on test | mean test gap (routed) | mean lift vs same-share random mix | shuffle-added CI above 0 | mean predicted test saving (routed) |
|---|---|---|---|---|---|---|---|---|---|
| r8w2 | M-ctrl | 22 | 8 | 14 | 3 | -0.75 | +0.20 | 3 | +10.2% |
| r8w2 | M-reg-plain-a0.1 | 22 | 7 | 15 | 7 | -1.74 | +0.14 | 0 | +20.5% |
| r8w2 | M-reg-plain-a1 | 22 | 1 | 21 | 0 | +0.01 | +0.01 | 0 | +5.3% |
| r8w2 | M-reg-cost-a0.1 | 22 | 7 | 15 | 6 | -1.48 | +0.14 | 1 | +17.5% |
| r8w2 | M-reg-cost-a1 | 22 | 1 | 21 | 0 | +0.01 | +0.01 | 0 | +5.3% |
| r8w2 | M-trip-a0.1 | 22 | 8 | 14 | 2 | -0.80 | +0.29 | 2 | +12.5% |
| r8w2 | M-trip-a1 | 22 | 7 | 15 | 2 | -0.72 | +0.32 | 1 | +9.6% |
| r8w2 | M-supcon-a0.1 | 22 | 7 | 15 | 1 | -0.69 | +0.12 | 1 | +8.4% |
| r8w2 | M-supcon-a1 | 22 | 7 | 15 | 3 | -1.17 | -0.05 | 0 | +16.2% |
| tiny | M-ctrl | 22 | 9 | 13 | 3 | -0.79 | +0.16 | 1 | +11.9% |
| tiny | M-reg-plain-a0.1 | 22 | 10 | 12 | 6 | -1.10 | +0.24 | 4 | +20.4% |
| tiny | M-reg-plain-a1 | 22 | 4 | 18 | 0 | -0.25 | +0.47 | 3 | +7.2% |
| tiny | M-reg-cost-a0.1 | 22 | 10 | 12 | 6 | -1.05 | +0.25 | 4 | +18.5% |
| tiny | M-reg-cost-a1 | 22 | 4 | 18 | 0 | -0.31 | +0.41 | 3 | +7.1% |
| tiny | M-trip-a0.1 | 22 | 7 | 15 | 2 | -0.55 | +0.23 | 1 | +6.7% |
| tiny | M-trip-a1 | 22 | 7 | 15 | 5 | -1.30 | -0.07 | 0 | +24.8% |
| tiny | M-supcon-a0.1 | 22 | 8 | 14 | 1 | -0.67 | +0.13 | 1 | +12.9% |
| tiny | M-supcon-a1 | 22 | 3 | 19 | 1 | -0.62 | +0.39 | 1 | +7.1% |

Total: 115 of 396 head locks routed, 281 fell back. Cascade-family lock (no head): 8 of 12 routed, 4 fell back. Control: 27 of 44 fell back; metric heads: 254 of 352.

### MNv3-L -> R101 cascade lock (the cascade family competing in every lock)

| B | obj | cal lock | test gap [CI] | test saving | leave R101 |
|---|---|---|---|---|---|
| 1 | lat | cascade escalate=0.05 | -1.27 [-1.98, -0.55] | +39.0% | 94.9% |
| 1 | ene | cascade escalate=0.05 | -1.27 [-1.97, -0.52] | +55.9% | 94.9% |
| 8 | lat | FALLBACK fixed R101 | +0.00 [+0.00, +0.00] | +0.0% | 0.0% |
| 8 | ene | cascade escalate=0.05 | -1.27 [-1.97, -0.52] | +27.9% | 94.9% |
| 16 | lat | FALLBACK fixed R101 | +0.00 [+0.00, +0.00] | +0.0% | 0.0% |
| 16 | ene | cascade escalate=0.05 | -1.27 [-1.97, -0.62] | +16.7% | 94.9% |
| 32 | lat | FALLBACK fixed R101 | +0.00 [+0.00, +0.00] | +0.0% | 0.0% |
| 32 | ene | FALLBACK fixed R101 | +0.00 [+0.00, +0.00] | -0.0% | 0.0% |
| 64 | lat | cascade escalate=0.4 | +1.70 [+1.39, +2.05] | +20.5% | 59.3% |
| 64 | ene | cascade escalate=0.15 | +0.90 [+0.35, +1.50] | +35.5% | 83.9% |
| 128 | lat | cascade escalate=0.2 | +1.60 [+0.92, +2.27] | +54.9% | 78.6% |
| 128 | ene | cascade escalate=0.05 | -1.26 [-2.12, -0.40] | +60.8% | 94.9% |

### Best routed lock per B and objective, control vs metric heads

Largest calibration saving among routed locks of that group; 'fb' = every lock of the group fell back. Cell: head / family, test gap, predicted test saving, leave-R101 share.

| obj | B | control r8w2 | metric r8w2 | control tiny | metric tiny |
|---|---|---|---|---|---|
| lat | 1 | ctrl sub: -1.85 pp, +21.7%, 78% | trip-a0.1 sub: -1.69 pp, +18.3%, 74% | ctrl sub: -1.11 pp, +1.7%, 51% | supcon-a1 sub: -1.58 pp, +6.2%, 63% |
| lat | 8 | fb | fb | fb | fb |
| lat | 16 | fb | fb | fb | fb |
| lat | 32 | fb | reg-plain-a0.1 batch: -1.80 pp, +6.8%, 71% | ctrl batch: -1.08 pp, +5.2%, 41% | trip-a1 batch: -1.52 pp, +12.1%, 52% |
| lat | 64 | ctrl batch: -0.51 pp, +4.8%, 15% | reg-plain-a0.1 batch: -1.51 pp, +30.3%, 74% | ctrl batch: -0.73 pp, +16.6%, 31% | reg-plain-a0.1 batch: -1.09 pp, +21.1%, 45% |
| lat | 128 | ctrl batch: -0.01 pp, +3.9%, 8% | supcon-a1 batch: -0.67 pp, +15.3%, 33% | ctrl batch: -0.58 pp, +7.4%, 13% | reg-plain-a0.1 sub: -1.34 pp, +24.8%, 70% |
| ene | 1 | fb | fb | fb | fb |
| ene | 8 | ctrl batch: -1.22 pp, +11.2%, 49% | trip-a0.1 batch: -0.99 pp, +14.5%, 55% | ctrl batch: -1.00 pp, +11.1%, 49% | supcon-a0.1 batch: -0.83 pp, +10.3%, 46% |
| ene | 16 | ctrl batch: -0.92 pp, +22.1%, 39% | supcon-a1 batch: -1.70 pp, +27.0%, 54% | ctrl batch: -0.24 pp, +15.1%, 17% | trip-a1 batch: -1.50 pp, +32.3%, 53% |
| ene | 32 | ctrl batch: -1.00 pp, +10.4%, 28% | reg-plain-a0.1 batch: -1.80 pp, +19.9%, 71% | ctrl batch: -1.08 pp, +21.1%, 41% | trip-a1 batch: -1.52 pp, +28.2%, 52% |
| ene | 64 | ctrl batch: -0.51 pp, +6.0%, 15% | reg-plain-a0.1 batch: -1.51 pp, +30.6%, 74% | ctrl batch: -0.73 pp, +20.3%, 31% | reg-plain-a0.1 batch: -1.09 pp, +24.8%, 45% |
| ene | 128 | ctrl batch: -0.01 pp, +1.8%, 8% | reg-plain-a0.1 sub: -1.92 pp, +21.9%, 79% | ctrl batch: -0.58 pp, +8.3%, 13% | reg-plain-a0.1 sub: -1.34 pp, +35.3%, 70% |

## Every routed lock (test 10k follow-up)

gap = test accuracy minus fixed R101 [95% image-bootstrap CI]; saving = predicted PC cost saving vs fixed R101 at the same B, router cost included (MobileViT-S estimated); random = gap of a random mix of the same choices; lift = gap - random; shuffle = routed minus difficulty-matched shuffle [CI]; cascade = MNv3-L->R101 at the same share leaving R101 (gap / saving). 'cheaper' = cheaper than the cascade lock on calibration.

| B | obj | backbone | head | family (setting) | cal gap / saving | test gap [CI] | leave R101 | models | test saving | random-mix gap | lift | shuffle added [CI] | cascade @ share | cheaper |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | lat | r8w2 | ctrl | sub (delta=0.015) | -1.00 / +21.2% | -1.85 [-2.51, -1.23] | 77.6% | R18 33%, R101 22%, MNv3-L 14%, R50 12%, R34 10%, MViT-S 6%, EffB0 2% | +21.7% | -3.01 | +1.16 | +1.19 [+0.69, +1.65] | +0.31 / -53.6% | no |
| 1 | lat | r8w2 | supcon-a0.1 | sub (delta=0.01) | -0.80 / +3.3% | -1.41 [-1.98, -0.79] | 67.2% | R101 33%, R34 27%, MNv3-L 17%, R50 7%, MViT-S 7%, R18 6%, EffB0 3% | +3.3% | -2.41 | +1.00 | +0.95 [+0.49, +1.41] | +0.54 / -41.4% | no |
| 1 | lat | r8w2 | trip-a0.1 | sub (delta=0.015) | -0.95 / +18.6% | -1.69 [-2.33, -1.04] | 74.1% | R18 30%, R101 26%, R50 14%, R34 12%, MNv3-L 10%, MViT-S 6%, EffB0 2% | +18.3% | -2.87 | +1.18 | +1.23 [+0.76, +1.69] | +0.39 / -49.1% | no |
| 1 | lat | r8w2 | trip-a1 | sub (delta=0.005) | -0.50 / +2.2% | -0.77 [-1.27, -0.29] | 60.6% | R101 39%, R34 18%, R50 15%, R18 13%, MNv3-L 7%, MViT-S 7%, EffB0 2% | +2.2% | -2.22 | +1.45 | +1.61 [+1.22, +2.05] | +0.73 / -33.4% | no |
| 1 | lat | tiny | ctrl | sub (delta=0.015) | -0.85 / +3.1% | -1.11 [-1.62, -0.58] | 51.0% | R101 49%, R18 18%, R34 13%, R50 9%, MNv3-L 6%, MViT-S 4%, EffB0 1% | +1.7% | -1.98 | +0.87 | +0.90 [+0.48, +1.35] | +1.17 / -19.7% | no |
| 1 | lat | tiny | supcon-a1 | sub (delta=0.02) | -1.00 / +6.2% | -1.58 [-2.15, -1.00] | 62.9% | R101 37%, R34 19%, R50 14%, MNv3-L 13%, R18 10%, MViT-S 5%, EffB0 2% | +6.2% | -2.27 | +0.69 | +0.73 [+0.31, +1.22] | +0.65 / -36.4% | no |
| 1 | lat | tiny | trip-a0.1 | sub (delta=0.015) | -0.55 / +1.3% | -1.24 [-1.80, -0.70] | 57.6% | R101 42%, R34 27%, R50 12%, MNv3-L 7%, R18 5%, MViT-S 4%, EffB0 3% | +1.6% | -2.14 | +0.90 | +0.94 [+0.51, +1.40] | +0.85 / -29.2% | no |
| 8 | ene | r8w2 | ctrl | batch (delta=0.01) | -0.83 / +9.8% | -1.22 [-1.71, -0.73] | 49.1% | R101 51%, MNv3-L 32%, MViT-S 9%, R50 3%, R18 2%, EffB0 2% | +11.2% | -1.44 | +0.22 | +0.22 [-0.22, +0.64] | +1.28 / -54.3% | no |
| 8 | ene | r8w2 | trip-a0.1 | batch (delta=0.015) | -0.94 / +13.3% | -0.99 [-1.57, -0.43] | 55.4% | R101 45%, MNv3-L 30%, MViT-S 11%, R50 7%, R18 3%, EffB0 3%, R34 1% | +14.5% | -1.66 | +0.67 | +0.67 [+0.25, +1.12] | +0.88 / -52.8% | no |
| 8 | ene | r8w2 | trip-a1 | batch (delta=0.015) | -0.89 / +11.5% | -1.16 [-1.70, -0.63] | 49.5% | R101 50%, MNv3-L 36%, MViT-S 8%, R50 4%, R18 1% | +12.0% | -1.43 | +0.27 | +0.37 [-0.03, +0.79] | +1.28 / -54.6% | no |
| 8 | ene | tiny | ctrl | batch (delta=0.02) | -1.00 / +12.0% | -1.00 [-1.54, -0.50] | 49.2% | R101 51%, MNv3-L 39%, MViT-S 9% | +11.1% | -1.40 | +0.40 | +0.39 [-0.03, +0.79] | +1.28 / -54.4% | no |
| 8 | ene | tiny | reg-cost-a0.1 | batch (delta=0.02) | -0.77 / +8.5% | -0.96 [-1.46, -0.45] | 49.7% | R101 50%, MNv3-L 38%, MViT-S 12% | +10.0% | -1.38 | +0.42 | +0.50 [+0.09, +0.91] | +1.27 / -54.4% | no |
| 8 | ene | tiny | reg-plain-a0.1 | batch (delta=0.02) | -0.83 / +8.7% | -0.87 [-1.41, -0.37] | 49.0% | R101 51%, MNv3-L 37%, MViT-S 12% | +9.4% | -1.36 | +0.49 | +0.57 [+0.16, +0.97] | +1.29 / -54.1% | no |
| 8 | ene | tiny | supcon-a0.1 | batch (delta=0.02) | -0.93 / +11.4% | -0.83 [-1.28, -0.36] | 45.7% | R101 54%, MNv3-L 41%, MViT-S 4% | +10.3% | -1.31 | +0.48 | +0.50 [+0.10, +0.86] | +1.38 / -54.2% | no |
| 8 | ene | tiny | trip-a0.1 | batch (delta=0.02) | -0.75 / +6.7% | -1.04 [-1.50, -0.53] | 43.1% | R101 57%, MNv3-L 34%, MViT-S 6%, R50 2%, EffB0 1% | +7.3% | -1.24 | +0.20 | +0.22 [-0.18, +0.60] | +1.54 / -53.9% | no |
| 16 | ene | r8w2 | ctrl | batch (delta=0.01) | -0.77 / +21.2% | -0.92 [-1.40, -0.46] | 38.9% | R101 61%, MNv3-L 26%, MViT-S 6%, R50 5%, EffB0 2% | +22.1% | -1.12 | +0.20 | +0.20 [-0.20, +0.62] | +1.68 / -16.7% | yes |
| 16 | ene | r8w2 | reg-cost-a0.1 | batch (delta=0.01) | -0.00 / +5.4% | +0.01 [-0.02, +0.04] | 1.0% | R101 99% | +5.4% | -0.02 | +0.03 | +0.04 [+0.01, +0.07] | -2.50 / +49.7% | no |
| 16 | ene | r8w2 | reg-cost-a1 | batch (delta=0.01) | +0.00 / +5.4% | +0.01 [+0.00, +0.03] | 0.2% | R101 100% | +5.3% | -0.00 | +0.01 | +0.01 [-0.00, +0.03] | -2.73 / +56.1% | no |
| 16 | ene | r8w2 | reg-plain-a0.1 | batch (delta=0.015) | -0.99 / +24.1% | -1.67 [-2.33, -1.03] | 73.6% | MViT-S 53%, R101 26%, MNv3-L 20% | +25.6% | -1.86 | +0.19 | +0.24 [-0.19, +0.68] | +0.39 / -11.6% | yes |
| 16 | ene | r8w2 | reg-plain-a1 | batch (delta=0.01) | -0.01 / +5.4% | +0.01 [+0.00, +0.03] | 0.2% | R101 100% | +5.3% | -0.00 | +0.01 | +0.01 [-0.00, +0.03] | -2.73 / +56.1% | no |
| 16 | ene | r8w2 | supcon-a0.1 | batch (delta=0.01) | -0.92 / +23.5% | -0.79 [-1.24, -0.33] | 34.6% | R101 65%, MNv3-L 31%, MViT-S 2%, EffB0 2% | +23.0% | -1.01 | +0.22 | +0.21 [-0.16, +0.59] | +1.89 / -18.0% | yes |
| 16 | ene | r8w2 | supcon-a1 | batch (delta=0.015) | -0.96 / +25.2% | -1.70 [-2.27, -1.12] | 54.4% | R101 46%, MNv3-L 33%, MViT-S 19%, R50 2% | +27.0% | -1.49 | -0.21 | -0.21 [-0.70, +0.21] | +0.93 / -10.1% | yes |
| 16 | ene | r8w2 | trip-a0.1 | batch (delta=0.01) | -0.54 / +13.9% | -0.75 [-1.14, -0.36] | 24.8% | R101 75%, MNv3-L 12%, MViT-S 7%, R50 6% | +14.3% | -0.70 | -0.05 | -0.04 [-0.43, +0.31] | +1.92 / -20.9% | no |
| 16 | ene | r8w2 | trip-a1 | batch (delta=0.015) | -0.65 / +19.7% | -1.16 [-1.61, -0.69] | 41.8% | R101 58%, MNv3-L 18%, R50 13%, MViT-S 9%, EffB0 1% | +20.0% | -1.20 | +0.04 | +0.10 [-0.30, +0.52] | +1.61 / -15.2% | yes |
| 16 | ene | tiny | ctrl | batch (delta=0.015) | -0.34 / +16.0% | -0.24 [-0.53, +0.02] | 16.8% | R101 83%, MNv3-L 12%, MViT-S 3%, EffB0 1% | +15.1% | -0.48 | +0.24 | +0.22 [-0.07, +0.50] | +1.01 / -17.4% | yes |
| 16 | ene | tiny | reg-cost-a0.1 | batch (delta=0.02) | -0.56 / +25.8% | -0.87 [-1.39, -0.36] | 48.8% | R101 51%, MNv3-L 30%, MViT-S 18% | +27.0% | -1.33 | +0.46 | +0.51 [+0.10, +0.95] | +1.29 / -12.9% | yes |
| 16 | ene | tiny | reg-cost-a1 | batch (delta=0.02) | -0.05 / +9.6% | -0.02 [-0.20, +0.15] | 6.9% | R101 93%, MNv3-L 4%, MViT-S 3% | +9.9% | -0.18 | +0.16 | +0.17 [+0.02, +0.34] | -0.80 / +9.6% | no |
| 16 | ene | tiny | reg-cost-a1 | sub (delta=0.01) | +0.05 / +4.5% | -0.03 [-0.08, +0.01] | 0.3% | R101 100% | +4.6% | -0.01 | -0.02 | -0.02 [-0.07, +0.02] | -2.60 / +53.4% | no |
| 16 | ene | tiny | reg-plain-a0.1 | batch (delta=0.02) | -0.59 / +25.9% | -0.83 [-1.38, -0.30] | 48.8% | R101 51%, MNv3-L 31%, MViT-S 18% | +27.2% | -1.33 | +0.50 | +0.54 [+0.11, +0.97] | +1.29 / -12.9% | yes |
| 16 | ene | tiny | reg-plain-a1 | batch (delta=0.02) | -0.05 / +9.7% | +0.00 [-0.17, +0.19] | 7.0% | R101 93%, MNv3-L 4%, MViT-S 4% | +10.0% | -0.19 | +0.19 | +0.20 [+0.02, +0.37] | -0.79 / +8.4% | no |
| 16 | ene | tiny | reg-plain-a1 | sub (delta=0.01) | +0.05 / +4.1% | -0.03 [-0.08, +0.01] | 0.4% | R101 100% | +4.1% | -0.01 | -0.02 | -0.01 [-0.06, +0.03] | -2.59 / +52.6% | no |
| 16 | ene | tiny | supcon-a0.1 | batch (delta=0.02) | -0.89 / +26.8% | -1.06 [-1.50, -0.58] | 39.2% | R101 61%, MNv3-L 30%, R50 3%, EffB0 3%, MViT-S 3% | +26.3% | -1.15 | +0.09 | +0.06 [-0.35, +0.47] | +1.67 / -16.1% | yes |
| 16 | ene | tiny | supcon-a1 | batch (delta=0.015) | -0.19 / +13.8% | -0.29 [-0.54, -0.04] | 12.8% | R101 87%, MNv3-L 12% | +14.0% | -0.37 | +0.08 | +0.10 [-0.12, +0.33] | +0.44 / -9.3% | no |
| 16 | ene | tiny | trip-a0.1 | batch (delta=0.02) | -0.56 / +20.3% | -0.86 [-1.31, -0.39] | 34.6% | R101 65%, MNv3-L 17%, R50 8%, MViT-S 5%, EffB0 5% | +21.3% | -1.02 | +0.16 | +0.10 [-0.32, +0.51] | +1.89 / -18.0% | yes |
| 16 | ene | tiny | trip-a1 | batch (delta=0.02) | -0.92 / +29.2% | -1.50 [-2.05, -0.98] | 52.6% | R101 47%, MNv3-L 38%, MViT-S 8%, EffB0 6%, R50 1% | +32.3% | -1.52 | +0.02 | +0.04 [-0.40, +0.49] | +1.04 / -10.9% | yes |
| 32 | ene | r8w2 | ctrl | batch (delta=0.01) | -0.57 / +9.6% | -1.00 [-1.47, -0.59] | 27.6% | R101 72%, MNv3-L 24%, MViT-S 3% | +10.4% | -0.79 | -0.21 | -0.20 [-0.57, +0.17] | +2.01 / -12.2% | yes |
| 32 | ene | r8w2 | reg-cost-a0.1 | batch (delta=0.015) | -0.93 / +18.4% | -1.82 [-2.44, -1.26] | 72.1% | MViT-S 60%, R101 28%, MNv3-L 12% | +20.3% | -1.79 | -0.04 | -0.01 [-0.40, +0.33] | +0.43 / -20.5% | yes |
| 32 | ene | r8w2 | reg-plain-a0.1 | batch (delta=0.015) | -0.98 / +18.5% | -1.80 [-2.43, -1.21] | 71.2% | MViT-S 59%, R101 29%, MNv3-L 12% | +19.9% | -1.76 | -0.04 | -0.02 [-0.40, +0.38] | +0.43 / -20.3% | yes |
| 32 | ene | r8w2 | supcon-a0.1 | batch (delta=0.01) | -0.73 / +11.4% | -0.75 [-1.16, -0.30] | 26.6% | R101 73%, MNv3-L 25%, MViT-S 1% | +10.6% | -0.77 | +0.02 | +0.00 [-0.39, +0.38] | +1.99 / -12.1% | yes |
| 32 | ene | r8w2 | supcon-a1 | batch (delta=0.015) | -0.86 / +16.2% | -1.66 [-2.19, -1.15] | 46.8% | R101 53%, MNv3-L 25%, MViT-S 21% | +16.9% | -1.25 | -0.41 | -0.41 [-0.85, +0.01] | +1.30 / -23.2% | yes |
| 32 | ene | r8w2 | trip-a0.1 | batch (delta=0.015) | -0.80 / +12.7% | -1.03 [-1.54, -0.51] | 39.1% | R101 61%, MNv3-L 24%, MViT-S 12%, R50 2% | +14.3% | -1.09 | +0.06 | +0.06 [-0.40, +0.48] | +1.67 / -16.4% | yes |
| 32 | ene | r8w2 | trip-a1 | batch (delta=0.015) | -0.45 / +9.8% | -0.80 [-1.27, -0.36] | 35.3% | R101 65%, MNv3-L 23%, MViT-S 12% | +12.5% | -0.97 | +0.17 | +0.19 [-0.19, +0.58] | +1.92 / -13.2% | yes |
| 32 | ene | tiny | ctrl | batch (delta=0.02) | -0.83 / +21.0% | -1.08 [-1.62, -0.55] | 41.3% | R101 59%, MNv3-L 33%, MViT-S 9% | +21.1% | -1.17 | +0.08 | +0.08 [-0.37, +0.48] | +1.65 / -17.6% | yes |
| 32 | ene | tiny | reg-cost-a0.1 | batch (delta=0.02) | -0.77 / +17.8% | -1.20 [-1.71, -0.63] | 47.4% | R101 53%, MViT-S 24%, MNv3-L 23% | +19.8% | -1.26 | +0.06 | +0.08 [-0.36, +0.55] | +1.29 / -23.1% | yes |
| 32 | ene | tiny | reg-plain-a0.1 | batch (delta=0.02) | -0.71 / +18.0% | -1.24 [-1.78, -0.73] | 46.8% | R101 53%, MNv3-L 24%, MViT-S 23% | +19.8% | -1.25 | +0.01 | +0.03 [-0.43, +0.45] | +1.30 / -23.2% | yes |
| 32 | ene | tiny | supcon-a0.1 | batch (delta=0.02) | -0.76 / +19.6% | -0.95 [-1.39, -0.56] | 32.1% | R101 68%, MNv3-L 30%, MViT-S 2% | +17.4% | -0.93 | -0.02 | -0.04 [-0.43, +0.33] | +1.91 / -12.2% | yes |
| 32 | ene | tiny | trip-a0.1 | batch (delta=0.02) | -0.35 / +8.2% | -0.55 [-0.88, -0.25] | 22.1% | R101 78%, MNv3-L 19%, MViT-S 4% | +10.1% | -0.63 | +0.08 | +0.07 [-0.25, +0.36] | +1.72 / -15.4% | yes |
| 32 | ene | tiny | trip-a1 | batch (delta=0.02) | -0.98 / +20.8% | -1.52 [-2.10, -0.99] | 51.6% | R101 48%, MNv3-L 44%, MViT-S 8% | +28.2% | -1.47 | -0.05 | -0.04 [-0.46, +0.35] | +1.12 / -25.8% | yes |
| 32 | lat | r8w2 | reg-cost-a0.1 | batch (delta=0.015) | -0.93 / +5.2% | -1.82 [-2.44, -1.20] | 72.1% | MViT-S 60%, R101 28%, MNv3-L 12% | +7.3% | -1.79 | -0.04 | -0.01 [-0.37, +0.36] | +0.43 / -42.1% | yes |
| 32 | lat | r8w2 | reg-plain-a0.1 | batch (delta=0.015) | -0.98 / +5.4% | -1.80 [-2.49, -1.19] | 71.2% | MViT-S 59%, R101 29%, MNv3-L 12% | +6.8% | -1.76 | -0.04 | -0.02 [-0.40, +0.36] | +0.43 / -42.0% | yes |
| 32 | lat | r8w2 | supcon-a1 | batch (delta=0.015) | -0.86 / +1.5% | -1.66 [-2.20, -1.15] | 46.8% | R101 53%, MNv3-L 25%, MViT-S 21% | +2.1% | -1.25 | -0.41 | -0.41 [-0.86, +0.01] | +1.30 / -51.0% | yes |
| 32 | lat | tiny | ctrl | batch (delta=0.02) | -0.83 / +5.0% | -1.08 [-1.56, -0.59] | 41.3% | R101 59%, MNv3-L 33%, MViT-S 9% | +5.2% | -1.17 | +0.08 | +0.08 [-0.32, +0.48] | +1.65 / -49.6% | yes |
| 32 | lat | tiny | reg-cost-a0.1 | batch (delta=0.02) | -0.77 / +2.6% | -1.20 [-1.71, -0.64] | 47.4% | R101 53%, MViT-S 24%, MNv3-L 23% | +4.6% | -1.26 | +0.06 | +0.08 [-0.38, +0.52] | +1.29 / -51.1% | yes |
| 32 | lat | tiny | reg-plain-a0.1 | batch (delta=0.02) | -0.71 / +2.7% | -1.24 [-1.76, -0.73] | 46.8% | R101 53%, MNv3-L 24%, MViT-S 23% | +4.6% | -1.25 | +0.01 | +0.03 [-0.40, +0.47] | +1.30 / -51.0% | yes |
| 32 | lat | tiny | supcon-a0.1 | batch (delta=0.02) | -0.76 / +3.3% | -0.95 [-1.39, -0.53] | 32.1% | R101 68%, MNv3-L 30%, MViT-S 2% | +1.2% | -0.93 | -0.02 | -0.04 [-0.46, +0.33] | +1.91 / -51.6% | yes |
| 32 | lat | tiny | trip-a1 | batch (delta=0.02) | -0.98 / +4.7% | -1.52 [-2.09, -0.93] | 51.6% | R101 48%, MNv3-L 44%, MViT-S 8% | +12.1% | -1.47 | -0.05 | -0.04 [-0.44, +0.39] | +1.12 / -50.5% | yes |
| 64 | ene | r8w2 | ctrl | batch (delta=0.01) | -0.32 / +7.3% | -0.51 [-0.85, -0.21] | 14.7% | R101 85%, MNv3-L 15% | +6.0% | -0.43 | -0.08 | -0.08 [-0.40, +0.22] | +0.80 / +35.0% | no |
| 64 | ene | r8w2 | reg-cost-a0.1 | batch (delta=0.015) | -0.86 / +27.5% | -1.46 [-2.19, -0.70] | 72.4% | MViT-S 67%, R101 28%, MNv3-L 5% | +30.0% | -1.75 | +0.29 | +0.31 [-0.11, +0.75] | +0.43 / +4.6% | no |
| 64 | ene | r8w2 | reg-plain-a0.1 | batch (delta=0.015) | -0.92 / +28.5% | -1.51 [-2.23, -0.80] | 73.7% | MViT-S 69%, R101 26%, MNv3-L 5% | +30.6% | -1.78 | +0.27 | +0.30 [-0.14, +0.74] | +0.39 / +2.5% | no |
| 64 | ene | r8w2 | supcon-a0.1 | batch (delta=0.01) | -0.48 / +9.7% | -0.83 [-1.29, -0.43] | 18.6% | R101 81%, MNv3-L 19% | +8.6% | -0.54 | -0.29 | -0.31 [-0.70, +0.07] | +1.29 / +34.6% | no |
| 64 | ene | r8w2 | supcon-a1 | batch (delta=0.015) | -0.57 / +16.1% | -0.92 [-1.44, -0.43] | 41.7% | R101 58%, MViT-S 21%, MNv3-L 21% | +19.5% | -1.10 | +0.18 | +0.18 [-0.28, +0.60] | +1.63 / +29.1% | no |
| 64 | ene | r8w2 | trip-a0.1 | batch (delta=0.015) | -0.41 / +11.5% | -0.76 [-1.20, -0.35] | 29.5% | R101 71%, MNv3-L 21%, MViT-S 8% | +14.1% | -0.82 | +0.06 | +0.05 [-0.35, +0.41] | +1.97 / +30.3% | no |
| 64 | ene | r8w2 | trip-a1 | batch (delta=0.015) | -0.36 / +6.3% | -0.49 [-0.86, -0.14] | 23.1% | R101 77%, MNv3-L 15%, MViT-S 8% | +9.8% | -0.63 | +0.14 | +0.14 [-0.18, +0.46] | +1.87 / +31.6% | no |
| 64 | ene | tiny | ctrl | batch (delta=0.02) | -0.74 / +23.1% | -0.73 [-1.23, -0.25] | 30.8% | R101 69%, MNv3-L 23%, MViT-S 8% | +20.3% | -0.86 | +0.13 | +0.10 [-0.30, +0.50] | +1.94 / +30.7% | no |
| 64 | ene | tiny | reg-cost-a0.1 | batch (delta=0.02) | -0.60 / +21.3% | -1.07 [-1.65, -0.50] | 45.5% | R101 54%, MViT-S 30%, MNv3-L 15% | +25.3% | -1.17 | +0.09 | +0.12 [-0.35, +0.57] | +1.38 / +26.7% | no |
| 64 | ene | tiny | reg-plain-a0.1 | batch (delta=0.02) | -0.62 / +21.8% | -1.09 [-1.62, -0.56] | 44.9% | R101 55%, MViT-S 30%, MNv3-L 15% | +24.8% | -1.15 | +0.05 | +0.07 [-0.35, +0.53] | +1.41 / +26.5% | no |
| 64 | ene | tiny | supcon-a0.1 | batch (delta=0.02) | -0.64 / +20.5% | -0.46 [-0.88, -0.09] | 23.1% | R101 77%, MNv3-L 23% | +16.8% | -0.67 | +0.21 | +0.19 [-0.17, +0.52] | +1.87 / +31.6% | no |
| 64 | ene | tiny | supcon-a1 | batch (delta=0.015) | -0.04 / +2.0% | +0.00 [+0.00, +0.00] | 0.0% | R101 100% | +1.3% | +0.00 | +0.00 | +0.00 [+0.00, +0.00] | - | no |
| 64 | ene | tiny | trip-a0.1 | batch (delta=0.02) | -0.16 / +8.0% | -0.01 [-0.22, +0.24] | 6.4% | R101 94%, MNv3-L 6% | +5.6% | -0.19 | +0.18 | +0.17 [-0.03, +0.39] | -0.89 / +33.4% | no |
| 64 | ene | tiny | trip-a1 | batch (delta=0.02) | -0.80 / +21.1% | -0.95 [-1.49, -0.41] | 39.7% | R101 60%, MNv3-L 35%, MViT-S 4% | +27.0% | -1.14 | +0.19 | +0.17 [-0.28, +0.60] | +1.69 / +29.2% | no |
| 64 | lat | r8w2 | ctrl | batch (delta=0.01) | -0.32 / +6.2% | -0.51 [-0.87, -0.22] | 14.7% | R101 85%, MNv3-L 15% | +4.8% | -0.43 | -0.08 | -0.08 [-0.41, +0.25] | +0.80 / +13.4% | no |
| 64 | lat | r8w2 | reg-cost-a0.1 | batch (delta=0.015) | -0.86 / +27.0% | -1.46 [-2.24, -0.71] | 72.4% | MViT-S 67%, R101 28%, MNv3-L 5% | +29.7% | -1.75 | +0.29 | +0.31 [-0.12, +0.75] | +0.43 / -3.0% | yes |
| 64 | lat | r8w2 | reg-plain-a0.1 | batch (delta=0.015) | -0.92 / +28.0% | -1.51 [-2.29, -0.74] | 73.7% | MViT-S 69%, R101 26%, MNv3-L 5% | +30.3% | -1.78 | +0.27 | +0.30 [-0.10, +0.72] | +0.39 / -4.0% | yes |
| 64 | lat | r8w2 | supcon-a0.1 | batch (delta=0.01) | -0.48 / +8.9% | -0.83 [-1.26, -0.43] | 18.6% | R101 81%, MNv3-L 19% | +7.6% | -0.54 | -0.29 | -0.31 [-0.69, +0.08] | +1.29 / +15.7% | no |
| 64 | lat | r8w2 | supcon-a1 | batch (delta=0.015) | -0.57 / +15.3% | -0.92 [-1.47, -0.41] | 41.7% | R101 58%, MViT-S 21%, MNv3-L 21% | +19.2% | -1.10 | +0.18 | +0.18 [-0.27, +0.64] | +1.63 / +20.7% | no |
| 64 | lat | r8w2 | trip-a0.1 | batch (delta=0.015) | -0.41 / +10.7% | -0.76 [-1.24, -0.34] | 29.5% | R101 71%, MNv3-L 21%, MViT-S 8% | +13.5% | -0.82 | +0.06 | +0.05 [-0.35, +0.43] | +1.97 / +17.4% | no |
| 64 | lat | r8w2 | trip-a1 | batch (delta=0.015) | -0.36 / +4.9% | -0.49 [-0.89, -0.16] | 23.1% | R101 77%, MNv3-L 15%, MViT-S 8% | +8.7% | -0.63 | +0.14 | +0.14 [-0.20, +0.47] | +1.87 / +16.5% | no |
| 64 | lat | tiny | ctrl | batch (delta=0.02) | -0.74 / +19.7% | -0.73 [-1.22, -0.28] | 30.8% | R101 69%, MNv3-L 23%, MViT-S 8% | +16.6% | -0.86 | +0.13 | +0.10 [-0.32, +0.53] | +1.94 / +17.9% | no |
| 64 | lat | tiny | reg-cost-a0.1 | batch (delta=0.02) | -0.60 / +17.3% | -1.07 [-1.64, -0.50] | 45.5% | R101 54%, MViT-S 30%, MNv3-L 15% | +21.6% | -1.17 | +0.09 | +0.12 [-0.33, +0.59] | +1.38 / +18.1% | no |
| 64 | lat | tiny | reg-plain-a0.1 | batch (delta=0.02) | -0.62 / +17.8% | -1.09 [-1.64, -0.50] | 44.9% | R101 55%, MViT-S 30%, MNv3-L 15% | +21.1% | -1.15 | +0.05 | +0.07 [-0.40, +0.54] | +1.41 / +18.0% | no |
| 64 | lat | tiny | supcon-a0.1 | batch (delta=0.02) | -0.64 / +17.0% | -0.46 [-0.85, -0.10] | 23.1% | R101 77%, MNv3-L 23% | +12.9% | -0.67 | +0.21 | +0.19 [-0.19, +0.53] | +1.87 / +16.5% | no |
| 64 | lat | tiny | trip-a0.1 | batch (delta=0.02) | -0.16 / +3.2% | -0.01 [-0.22, +0.22] | 6.4% | R101 94%, MNv3-L 6% | +0.5% | -0.19 | +0.18 | +0.17 [-0.04, +0.37] | -0.89 / +11.9% | no |
| 64 | lat | tiny | trip-a1 | batch (delta=0.02) | -0.80 / +17.7% | -0.95 [-1.46, -0.37] | 39.7% | R101 60%, MNv3-L 35%, MViT-S 4% | +24.1% | -1.14 | +0.19 | +0.17 [-0.29, +0.58] | +1.69 / +20.5% | no |
| 128 | ene | r8w2 | ctrl | batch (delta=0.01) | -0.10 / +0.3% | -0.01 [-0.19, +0.18] | 7.7% | R101 92%, MNv3-L 8% | +1.8% | -0.22 | +0.21 | +0.21 [+0.02, +0.38] | -0.46 / +61.5% | no |
| 128 | ene | r8w2 | reg-cost-a0.1 | sub (delta=0.015) | -0.80 / +20.0% | -1.88 [-2.65, -1.14] | 79.7% | MViT-S 43%, MNv3-L 31%, R101 20%, EffB0 5% | +21.7% | -2.12 | +0.23 | +0.41 [-0.01, +0.85] | +0.31 / +7.5% | no |
| 128 | ene | r8w2 | reg-plain-a0.1 | sub (delta=0.015) | -0.79 / +21.1% | -1.92 [-2.63, -1.29] | 79.4% | MViT-S 43%, MNv3-L 30%, R101 21%, EffB0 6% | +21.9% | -2.11 | +0.18 | +0.36 [-0.10, +0.77] | +0.31 / +7.1% | no |
| 128 | ene | r8w2 | supcon-a0.1 | batch (delta=0.01) | -0.22 / +3.4% | -0.12 [-0.34, +0.05] | 7.7% | R101 92%, MNv3-L 8% | +1.8% | -0.22 | +0.10 | +0.09 [-0.12, +0.26] | -0.46 / +61.5% | no |
| 128 | ene | r8w2 | supcon-a1 | batch (delta=0.015) | -0.21 / +9.9% | -0.67 [-1.10, -0.26] | 33.3% | R101 67%, MViT-S 27%, MNv3-L 6% | +13.1% | -0.82 | +0.15 | +0.14 [-0.29, +0.56] | +1.91 / +48.9% | no |
| 128 | ene | r8w2 | trip-a0.1 | batch (delta=0.015) | -0.16 / +2.5% | -0.21 [-0.45, -0.01] | 14.1% | R101 86%, MViT-S 8%, MNv3-L 6% | +4.3% | -0.37 | +0.16 | +0.14 [-0.11, +0.37] | +0.74 / +59.4% | no |
| 128 | ene | tiny | ctrl | batch (delta=0.02) | -0.61 / +19.4% | -0.58 [-0.97, -0.21] | 12.8% | R101 87%, MNv3-L 9%, MViT-S 4% | +8.3% | -0.35 | -0.23 | -0.24 [-0.66, +0.13] | +0.44 / +60.0% | no |
| 128 | ene | tiny | reg-cost-a0.1 | batch (delta=0.02) | -0.46 / +16.2% | -1.16 [-1.79, -0.60] | 44.9% | R101 55%, MViT-S 38%, MNv3-L 6% | +22.1% | -1.09 | -0.07 | -0.03 [-0.56, +0.43] | +1.41 / +38.0% | no |
| 128 | ene | tiny | reg-cost-a0.1 | sub (delta=0.02) | -0.76 / +21.9% | -0.88 [-1.54, -0.25] | 55.5% | MNv3-L 49%, R101 44%, MViT-S 6% | +22.9% | -1.60 | +0.72 | +0.87 [+0.43, +1.29] | +0.88 / +22.9% | no |
| 128 | ene | tiny | reg-cost-a1 | sub (delta=0.02) | -0.73 / +11.5% | -0.59 [-1.17, -0.02] | 48.9% | R101 51%, MNv3-L 35%, MViT-S 14% | +9.6% | -1.33 | +0.74 | +0.85 [+0.42, +1.27] | +1.29 / +32.4% | no |
| 128 | ene | tiny | reg-plain-a0.1 | batch (delta=0.02) | -0.47 / +16.6% | -0.96 [-1.55, -0.47] | 38.5% | R101 62%, MViT-S 32%, MNv3-L 6% | +19.2% | -0.94 | -0.02 | +0.01 [-0.47, +0.51] | +1.70 / +43.1% | no |
| 128 | ene | tiny | reg-plain-a0.1 | sub (delta=0.025) | -0.94 / +37.3% | -1.34 [-2.03, -0.62] | 69.8% | MNv3-L 65%, R101 30%, MViT-S 5% | +35.3% | -2.00 | +0.66 | +0.82 [+0.34, +1.23] | +0.46 / +15.3% | no |
| 128 | ene | tiny | reg-plain-a1 | sub (delta=0.02) | -0.62 / +12.5% | -0.49 [-1.03, +0.06] | 49.2% | R101 51%, MNv3-L 35%, MViT-S 14% | +10.8% | -1.35 | +0.86 | +0.96 [+0.58, +1.35] | +1.28 / +32.1% | no |
| 128 | ene | tiny | supcon-a0.1 | batch (delta=0.02) | -0.47 / +15.8% | -0.33 [-0.69, -0.02] | 12.8% | R101 87%, MNv3-L 13% | +9.7% | -0.37 | +0.04 | +0.05 [-0.29, +0.33] | +0.44 / +60.0% | no |
| 128 | ene | tiny | trip-a0.1 | batch (delta=0.02) | -0.02 / +0.9% | -0.11 [-0.34, +0.00] | 1.3% | R101 99%, MNv3-L 1% | +0.2% | -0.04 | -0.07 | -0.07 [-0.33, +0.05] | -2.41 / +65.9% | no |
| 128 | ene | tiny | trip-a1 | batch (delta=0.02) | -0.54 / +15.4% | -1.32 [-2.00, -0.75] | 32.1% | R101 68%, MNv3-L 32% | +25.6% | -0.93 | -0.39 | -0.38 [-0.92, +0.19] | +1.90 / +49.6% | no |
| 128 | lat | r8w2 | ctrl | batch (delta=0.01) | -0.10 / +2.3% | -0.01 [-0.18, +0.16] | 7.7% | R101 92%, MNv3-L 8% | +3.9% | -0.22 | +0.21 | +0.21 [+0.04, +0.39] | -0.46 / +52.0% | no |
| 128 | lat | r8w2 | reg-cost-a0.1 | sub (delta=0.015) | -0.80 / +7.1% | -1.88 [-2.59, -1.21] | 79.7% | MViT-S 43%, MNv3-L 31%, R101 20%, EffB0 5% | +7.8% | -2.12 | +0.23 | +0.41 [-0.06, +0.85] | +0.31 / +2.8% | no |
| 128 | lat | r8w2 | reg-plain-a0.1 | sub (delta=0.015) | -0.79 / +7.9% | -1.92 [-2.63, -1.24] | 79.4% | MViT-S 43%, MNv3-L 30%, R101 21%, EffB0 6% | +8.3% | -2.11 | +0.18 | +0.36 [-0.13, +0.82] | +0.31 / +3.0% | no |
| 128 | lat | r8w2 | supcon-a0.1 | batch (delta=0.01) | -0.22 / +5.4% | -0.12 [-0.35, +0.05] | 7.7% | R101 92%, MNv3-L 8% | +3.9% | -0.22 | +0.10 | +0.09 [-0.12, +0.27] | -0.46 / +52.0% | no |
| 128 | lat | r8w2 | supcon-a1 | batch (delta=0.015) | -0.21 / +12.0% | -0.67 [-1.10, -0.28] | 33.3% | R101 67%, MViT-S 27%, MNv3-L 6% | +15.3% | -0.82 | +0.15 | +0.14 [-0.27, +0.56] | +1.91 / +45.2% | no |
| 128 | lat | r8w2 | trip-a0.1 | batch (delta=0.015) | -0.16 / +4.5% | -0.21 [-0.44, -0.02] | 14.1% | R101 86%, MViT-S 8%, MNv3-L 6% | +6.4% | -0.37 | +0.16 | +0.14 [-0.10, +0.39] | +0.74 / +54.0% | no |
| 128 | lat | r8w2 | trip-a1 | batch (delta=0.015) | -0.18 / +1.9% | -0.20 [-0.47, +0.03] | 9.0% | R101 91%, MViT-S 9% | +1.7% | -0.21 | +0.01 | +0.03 [-0.25, +0.26] | -0.22 / +52.9% | no |
| 128 | lat | tiny | ctrl | batch (delta=0.02) | -0.61 / +18.4% | -0.58 [-0.99, -0.23] | 12.8% | R101 87%, MNv3-L 9%, MViT-S 4% | +7.4% | -0.35 | -0.23 | -0.24 [-0.63, +0.11] | +0.44 / +53.4% | no |
| 128 | lat | tiny | reg-cost-a0.1 | batch (delta=0.02) | -0.46 / +15.4% | -1.16 [-1.82, -0.57] | 44.9% | R101 55%, MViT-S 38%, MNv3-L 6% | +21.3% | -1.09 | -0.07 | -0.03 [-0.56, +0.47] | +1.41 / +35.4% | no |
| 128 | lat | tiny | reg-cost-a0.1 | sub (delta=0.02) | -0.76 / +10.8% | -0.88 [-1.51, -0.31] | 55.5% | MNv3-L 49%, R101 44%, MViT-S 6% | +10.8% | -1.60 | +0.72 | +0.87 [+0.42, +1.32] | +0.88 / +24.2% | no |
| 128 | lat | tiny | reg-cost-a1 | sub (delta=0.02) | -0.73 / +5.2% | -0.59 [-1.20, -0.01] | 48.9% | R101 51%, MNv3-L 35%, MViT-S 14% | +4.1% | -1.33 | +0.74 | +0.85 [+0.42, +1.25] | +1.29 / +32.2% | no |
| 128 | lat | tiny | reg-plain-a0.1 | batch (delta=0.02) | -0.47 / +15.7% | -0.96 [-1.53, -0.45] | 38.5% | R101 62%, MViT-S 32%, MNv3-L 6% | +18.4% | -0.94 | -0.02 | +0.01 [-0.47, +0.49] | +1.70 / +40.4% | no |
| 128 | lat | tiny | reg-plain-a0.1 | sub (delta=0.025) | -0.94 / +25.9% | -1.34 [-2.08, -0.67] | 69.8% | MNv3-L 65%, R101 30%, MViT-S 5% | +24.8% | -2.00 | +0.66 | +0.82 [+0.36, +1.25] | +0.46 / +12.0% | no |
| 128 | lat | tiny | reg-plain-a1 | sub (delta=0.02) | -0.62 / +5.5% | -0.49 [-1.02, +0.06] | 49.2% | R101 51%, MNv3-L 35%, MViT-S 14% | +4.0% | -1.35 | +0.86 | +0.96 [+0.57, +1.34] | +1.28 / +31.8% | no |
| 128 | lat | tiny | supcon-a0.1 | batch (delta=0.02) | -0.47 / +14.8% | -0.33 [-0.70, -0.02] | 12.8% | R101 87%, MNv3-L 13% | +8.7% | -0.37 | +0.04 | +0.05 [-0.31, +0.35] | +0.44 / +53.4% | no |
| 128 | lat | tiny | trip-a1 | batch (delta=0.02) | -0.54 / +14.4% | -1.32 [-2.03, -0.76] | 32.1% | R101 68%, MNv3-L 32% | +24.5% | -0.93 | -0.39 | -0.38 [-0.98, +0.18] | +1.90 / +46.3% | no |

Forced arms (cheapest routed setting inside the budget, evaluated although a fixed model won) are in routers/test/test_rows.json; they are not counted as routing wins.

