# Before-inference routers on larger banks (+LCNet-075, +DINO-RN50, all 17), PC offline, A40 cost model

**Bottom line: no router beats the best fixed classifier at any batch size from B1 to B128.** If DINO-RN50 holds up, the best fixed
classifier is DINO-RN50, not R101. Swapping R101 for fixed DINO-RN50 saves 38–45% latency and energy, at +0.56 pp test
accuracy (cal +0.60). That is larger than anything a router adds on top. Caveat: DINO-RN50 was trained with a different recipe
(AdamW, timm weights, GPU CutMix). The HPC recipe control (supervised R50/R101 with DINO's recipe) is still running, so part
of its lead may come from the recipe rather than the DINO pretraining.

## Setup
- **Banks.** bank9 = 8 HPC models + MobileViT-S. bank10 = bank9 + LCNet-075. bank11 = bank10 + DINO-RN50.
  bank17 = bank11 + LCNet-050, MNv3-S-0.75, ShuffleNetV2-x0.5, ConvNeXt-Atto, ConvNeXt-Femto, CLIP-RN50.
- **Alignment.** The new npz files have the same labels and roles as the bank arrays (dev 8k / cal 2k / test 10k).
  The R101 + DINO probability average on cal reproduces results.md exactly (87.40%).
- **Routers.** All re-fitted on dev 8k from saved router features (no classifier re-runs):
  - ARoute (ResNet8x2 confidence)
  - ResNet8x2 correctness head
  - blended TinyCNN (lookup + head)
  - pixel wide32 direct
  - semantic-7 TinyCNN clusters
  - CMA-ES over a linear layer on pooled ResNet8x2 features (runs fine on the PC)

  Each picks one model per request at B8–B128 and per image at B1.
- **Lock.** On cal 2k (30 request draws): the cheapest setting within 1 pp of the reference. Fixed classifiers compete, and a
  fixed winner counts as a fallback. Test 10k is a follow-up (already seen, so not blind). The random-mix control uses the same
  per-request choices shuffled over requests, so its cost is identical.
- **Costs.**
  - A40 TensorRT FP16 per image for the 8 HPC models.
  - DINO-RN50 = R50 engine (same architecture).
  - All other new models are **estimates**: a similar engine × the A40 PyTorch B64 ratio from pb_bench.
  - Router overhead is an **estimate**: the PC GPU-time ratio to R101 × A40 R101. It is 3–17% for ResNet8x2, 2–11% for
    TinyCNN and 1–5% for wide32. PC timings vary by about ±3 points between runs.

## Verdict per batch size (test follow-up; "OK" = within 1 pp of the reference on test and cheaper than the best fixed classifier)

| B | ref R101, bank without DINO (bank9/10) | ref R101, DINO in bank (bank11/17) | ref DINO-RN50 (any bank) |
|---|---|---|---|
| 1 | Not robust. 10/10 locks route (20–40% saving on cal), but only sem7 (bank9) stays within 1 pp on test: −0.94 pp, 19.8% latency saving. Lift over random mix +0.86 pp (single draw, no interval). | No. 5/10 route, and none stays within 1 pp on test. | No. 0–3 routed locks, none within 1 pp on test. |
| 8 | No. 3 locks OK, best wide32 −0.41 pp / 5.6% energy, but the lift interval includes 0. | No. One OK lock: blended, 0.7% energy at −0.59 pp. | No. One routed lock (bank11/17), outside 1 pp on test. |
| 16 | No. 8 OK locks, e.g. ResNet8x2 head −0.95 pp / 13.6% energy, but every lift interval includes 0. | No. Nothing OK. | No. All fallback. |
| 32 | No. Up to 18% saving (sem7, −1.00 pp), lift interval includes 0. | No. Best ResNet8x2 head −0.85 pp / 4.2% energy vs DINO, lift ~0. | No. Best blended −0.85 pp / 2.2% energy, lift +0.03. |
| 64 | No. Up to 17% saving (sem7, −0.97 pp), lift ~0. | No. Best ResNet8x2 head −0.70 pp / 11.8% latency vs DINO, lift interval [−0.12, +0.42]. | No. Best 2.8–3.6% saving at −0.54 to −0.87 pp, lift ~0. |
| 128 | No. Up to 14% saving, lift ~0. | No. CMA-ES −0.72 to −0.85 pp / 15–18% saving vs DINO, lift ~0. | No. Best 6.4% (CMA-ES, −0.75 pp), lift −0.02. |

"Lift ~0" means the router's model mix does as well as the same mix given to random requests. The savings come from mixing
in MNv3-L, MobileViT-S or LCNet-075, not from routing. Across all 226 routed locks, no B8–B128 lock has a lift interval
that excludes 0. Many cal locks also miss 1 pp on test: ARoute loses 1.0–1.9 pp vs R101 at every B.

## Do the new models help routing?
- **LCNet-075.** bank10 gives the same locks as bank9 at B8–B128 (LCNet-075 share 2% of routed requests). It shows up only
  at B1, where ARoute pairs it with DINO/R101 (about 50/50). Those B1 locks lose 1.2–1.5 pp on test.
- **DINO-RN50.** It changes the reference, not the routing. With DINO in the bank, routers send 60% of requests to DINO and
  34% to MNv3-L. DINO's cost (0.55–0.62× R101) leaves less room to save, and almost every cell falls back.
- **All 17.** bank17 ≈ bank11. The six extra models together get <0.5% of routed requests.

Files:
- tables: report_tables.md (all cells and every routed lock)
- raw results: results.json
- PC timing ratios: router_cost.json
- script: pc_tests/bank_lcnet_dino.py
