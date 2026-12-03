# Route-then-batch: one classifier per batch, chosen before inference, with full batches (3 Dec 2026)

PC files read only (saved scores and logits); computed offline in the cloud. Nothing was re-run on the PC or the A40.
Savings are A40 cost-table predictions (A40 TensorRT FP16 per-image cost; LCNet-075, MobileViT-S and router overhead are estimates). Not measured end to end.

## Idea
Every earlier router made one decision for a batch that had already been formed at random, so its per-image signal was averaged away
(lift over the same-share random mix ~0 at B8–B128 in every bank). Route-then-batch reverses the order: the cheap router scores each
image on arrival, puts it in the queue of the classifier it picks, and a queue is dispatched when it holds B images. Every GPU call is
still one classifier on a full batch of B, chosen before inference. No classifier runs twice (not a cascade), and no sub-batches
(the PC serving loop showed splits were 46–69% slower). The cost is queueing delay.
stream_router/ did not cover this: it only tested class-persistent streams with feedback from the previous batch.

## Protocol
- Scores: the existing bank_lcnet_dino routers (fitted on dev 8k). Rule per image: cheapest model at batch B with S_m >= S_anchor − delta.
- Lock on router_calibration 2k: cheapest delta whose 95% bootstrap lower bound of the gap to the reference is >= −1 pp ("lb", the evo-v2 rule).
  The older "edge" rule (point estimate >= −1 pp) is also reported. A fixed classifier at least as cheap means fallback.
- Queue-feasible bank ("q5"): models with < 5% calibration share are dropped before locking, so queues fill. **This threshold was picked
  after seeing partial-flush rates in the first run on test**, so treat q5 as a follow-up choice, not pre-registered.
- Test 10k: follow-up comparison (seen before, not blind). Controls on test: same-share random assignment (same cost) and a
  difficulty-matched shuffle (assignments shuffled within deciles of the router's own anchor score). 300 image bootstraps.
- Queue simulation on a random test stream: per-model queues, dispatch at B, timeout flush when the oldest image has waited 4B arrivals;
  partial batches charged at interpolated per-image cost. Wait reported in arrivals and as a multiple of fixed's mean batch-fill wait.

## Headline (bank10 = 8 HPC + MobileViT-S + LCNet-075; blended TinyCNN router; q5; lb lock; ref R101)
| B | test gap vs R101 | latency saving (table / queue sim) | energy saving (table / queue sim) | lift vs random | lift vs difficulty-matched | mean wait vs fixed | images in partial batches |
|---|---|---|---|---|---|---|---|
| 1 | −0.04 | 7.2 / – | 9.0 / – | +1.08 [+0.51, +1.71] | +0.98 [+0.47, +1.61] | – | – |
| 8 | −0.04 | 8.2 / 1.8 | 10.4 / 6.4 | +1.07 [+0.41, +1.71] | +0.99 [+0.30, +1.61] | 2.5× | 24% |
| 16 | −0.04 | 8.6 / 2.9 | 10.0 / 6.7 | +1.09 | +0.97 | 2.3× | 26% |
| 32 | −0.04 | 13.1 / 9.8 | 13.6 / 11.9 | +1.10 [+0.54, +1.69] | +0.98 [+0.44, +1.61] | 2.2× | 27% |
| 64 | −0.04 | 16.5 / 15.2 | 16.6 / 15.9 | +1.10 [+0.46, +1.66] | +1.03 [+0.45, +1.63] | 2.1× | 27% |
| 128 | −0.04 | 18.5 / 17.7 | 18.5 / 17.9 | +1.05 [+0.42, +1.69] | +0.95 [+0.32, +1.56] | 2.1× | 27% |
Calibration: −0.05 pp, savings within 0.2 points of test. Shares: R101 73.5%, MNv3-L 14.0%, LCNet-075 7.3%, R18 5.3%.
p95 wait at B64 is 217 arrivals (fixed R101: ~61), so per-request tail latency gets worse; the gain is throughput and energy.

## Other arms (lb lock; details in q5table.txt and table.txt)
- bank9 blended: +0.12 to +0.20 pp vs R101 at 4–15% saving; lift vs difficulty-matched +0.9 to +1.0, CI excludes 0.
- sem7 (bank9/10): +0.11 to +0.17 pp at 3–8% saving (B32–B128); beats difficulty-matched by ~0.5, CI excludes 0.
- wide32 pixel router: −0.58 pp at 9–15%; lift CIs include 0 (no real signal).
- r8head: every lb lock falls back; edge locks lose 1.8–2.1 pp on test.
- ARoute (ResNet8x2 confidence, 2 models): −0.2 to −0.6 pp at 13–35% saving, lift vs random +2 to +4 pp, but **lift vs difficulty-matched ≈ 0**:
  it is easy/hard → small/big routing, so it is a baseline, not the contribution.
- With DINO-RN50 in the bank (bank11, ref DINO): only 3–6% saving at −0.25 to −0.4 pp, lift CIs include 0. If DINO stays the best fixed
  classifier after the recipe control, route-then-batch adds little on top of it.
- Edge locks: 182 of 209 (first run) miss 1 pp on test. The lb lock: all 108 + 76 routed locks stay within 1 pp on test.

## What this does and doesn't show
- First one-classifier-per-batch design whose lift over both the random mix and the difficulty-matched shuffle excludes 0 at B8–B128.
  The same router scores used one-per-random-batch earlier had lift ~0. The difference is the batch formation, not the router.
- The saving is modest (15–18% at B64–B128 vs R101, about 2–10% at B8–B16 after partial flushes) and depends on cost-table estimates.
- Unmeasured: real dispatch overhead with interleaved models, router cost on the A40, queueing delay under a real arrival process.
Next: measured serving loop (PC first, then A40) with all bank models resident.

## Follow-up: bank11 (+DINO) and bank17 (all 17), references R101, DINO-RN50 and supervised R50 (rtb_bank17.py, b17table.txt)
Same protocol (q5, lb lock, test follow-up). Each lock may use DINO or the reference as the anchor; the choice is made on calibration.
- **vs DINO-RN50 (bank11 and bank17):** 20 and 19 routed locks out of 60, all within 1 pp on test, but only 2–6% saving at −0.25 to −0.4 pp,
  and every strengths-router lift interval includes 0. The rest fall back to fixed DINO. ARoute saves more (17–23% at B64, −0.5 to −0.6 pp), but its
  difficulty-matched lift is ~0, so that is easy/hard routing.
- **vs supervised R50:** R50 is weak (80.65 cal / 81.33 test). MNv3-L is within 1 pp of it at about 0.3× the cost, so the fair comparator is fixed
  MNv3-L. Routed locks save 2–21% vs MNv3-L on the table, but lift intervals include 0, and sem7/r8head locks lose 0.9–1.3 pp vs R50 on test
  (7 of 21 lb locks miss 1 pp). No reliable win.
- **bank17 ≈ bank11.** The six extra models get almost no share (LCNet-050 6% in one sem7 lock).
- Reading: route-then-batch beats fixed R101 when DINO is not in the bank. Fixed DINO-RN50 is the harder baseline, and nothing reliably beats it.
