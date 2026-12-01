# Cluster routers without ResNet101, with MobileViT-S (PC cost model)

## Summary

Verdict: removing ResNet101 and adding MobileViT-S makes the cluster routers look better on paper, but they still learn no
routing signal. MobileViT-S becomes the reference (best fixed model on calibration 2k: 83.15%). The routed locks mostly send
whole requests to MNv3-L (81.75% on calibration, only 1.4 pp below the reference). Their test accuracy and predicted
savings are what a random mix of MNv3-L and MobileViT-S at the same share would give: lift over that mix is about 0, and
so is the gain over a difficulty-matched shuffle.

- Bank: R18, R34, R50, MobileViT-S (in ResNet101's slot), MNv3-S, MNv3-L, EffB0, ShuffleNetV2. The MobileViT-S logits
  (artifacts/scratch32_diversity_v1/vit_*.npz, timm mobilevit_s.cvnets_in1k, 128 px input, trained on classifier_train 40k,
  selected on classifier_validation) match the HPC bank dumps exactly: same image order, labels and dev/calibration roles,
  and the same test order. Accuracy: dev 8k 83.21%, calibration 83.15%, test 82.02%.
- MobileViT-S cost is an ESTIMATE, not part of the measured bank table. pc_tests/vit_cost_ratio.py timed
  MobileViT-S against ResNet101 the same way on the RTX 2060 (random weights, FP16, sub-batch 1-128). The ResNet101
  latency/energy entries were then scaled by that ratio: 0.73 at B1, 0.72 at B8, 0.80 at B16, 0.68 at B32, 0.52-0.53 at
  B64-B128. Energy is assumed to scale like latency. The trained MobileViT-S weights are not on this PC, so it is not in
  the PC serving bank, and no router arm could be timed with it.
- There is no pairwise (pv-sub2) comparison: the saved pairwise head has no MobileViT-S output. The cascade baseline is
  MNv3-L -> MobileViT-S.

Step 1, oracle (true class or cluster, dev halves fitted and evaluated both ways; details in no_r101_vit/oracle.md):
- Design B (per-class good sets), delta 0: -1.19 pp at 85% leaving the reference. This misses the budget.
- Design A, best rows: spectral-conf5 delta 0 at +0.06 pp, agglo-conf5/conf10 delta 0 at -0.00/-0.09 pp, all with
  44-46% leaving. At the same share the cascade gives +0.27 to +0.30 pp. The oracle is again less accurate than the
  cascade at matched share, though the gap is smaller than with ResNet101 (0.2-0.3 pp instead of 0.4-2 pp).
- Predicted oracle saving at those rows: B1 +21 to +24% with no router (-15 to -20% once a ResNet8x2-sized router is
  added), B8 about -130% (sub-batches), B128 +10 to +13%. The cascade at the same share: B1 -44%, B8 -110%, B128 +10%.

Steps 2-3, routers (Design B and A heads on ResNet8x2 and on TinyCNN pre40k; locked on calibration 2k, test 10k as a
follow-up; details in no_r101_vit/routers/routers.md):
- 264 locks: 93 routed, 171 fell back to fixed MobileViT-S. Every lock falls back at B8-B64 latency except a few B32/B64.
  The cascade lock itself falls back at B8-B64 latency and B32/B64 energy.
- 91 routed locks send more than 1% away. On test their gap vs MobileViT-S is -1.43 to +0.11 pp, and 88 of the 91 stay
  within 1 pp. Predicted savings are up to about 50% (for example TinyCNN B-d0 one-model-per-request at B128: -0.42 pp,
  +50% energy). Most send 13-84% of requests to MNv3-L.
- This is not routing:
  - Lift over a random mix of the same models at the same share is between -0.39 and +0.61 pp, and under 0.3 pp in 77 of 91.
  - Gain over the difficulty-matched shuffle has a CI above 0 in only 10 of 91 locks, and those are per-image locks.
  - The same saving comes from sending a random share of requests to MNv3-L.
- Cascade at matched share on test: -0.11 to +2.7 pp more accurate than the router (more accurate in all but a couple
  of near-zero-share locks). In the PC cost model it is more expensive at B8-B64 (sub-batch overhead) and similar at B128.
- 68 locks are non-fallback and cheaper than the cascade lock on calibration, which would trigger PC timing. They were not
  timed: MobileViT-S is not in the PC serving bank (weights not on this PC, cost itself an estimate). Given lift of about
  0 over the random mix, timing would not change the verdict.

Implication: in a bank whose reference is only about 1.4 pp above a cheap model, a one-model-per-request "router" can
meet the 1 pp budget by mixing in the cheap model at random. The fair baseline for such locks is that random mix (or a fixed
mixing share), not only fixed classifiers. The cluster heads do not beat it.

Files: pc_tests/cluster_no_r101.py (builds the bank and runs both steps), pc_tests/vit_cost_ratio.py,
no_r101_vit/vit_cost_ratio.json, no_r101_vit/oracle.md/.json, no_r101_vit/routers/ (routers.md, calibration/lock.json,
test/test_rows.json, heads). The inputs (rebuilt bank npz and cost table) and the score npz files stay local.
