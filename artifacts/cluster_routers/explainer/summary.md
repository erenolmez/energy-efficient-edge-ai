# Clustering explainer (accuracy only; no AUROC/AUC/Brier)

Data: dev 8k fits everything, calibration 2k scores it (bank12, A40 trt_fp16 pipeline B1 costs, router charge 14% of R101 on every image). The official 10k test was NOT opened; figs 4 and 5 re-plot older, already-reported locked results (9-model bank, PC cost model). "Cal gap" is at the cheapest policy locked on that same 2k (optimistic by construction); lift over a matched-share random mix is the honest signal.

## Figures (`figs/`, dpi 150)
1. `fig1_tsne_ResNet8x2.png`, `fig1_tsne_ImageNetR18.png` - t-SNE (UMAP not installed) coloured by semantic-7, superclass20, vis-hand, vis-r18in, error-pattern, metric-embedding clusters and best cheapest-correct model (almost all LCNet, so uninformative as a map).
2. `fig2_heat_{semantic-7,vis-r18in_k8,vis-hand_k8,error-pattern_k8,metric-embedding_k8}.png` - per-cluster accuracy of each of 12 models minus R101 (calibration).
3. `fig3_gallery_{vis-r18in_k8,vis-hand_k8,error-pattern_k8,semantic-7}.png` - 8 random dev images per cluster.
4. `fig4_cluster_size_saving_fallback.png` - saved cluster routers: saving at calibration lock and locked test follow-up, gaps, fallback.
5. `fig5_oracle_vs_actual.png` - perfect-membership ceiling vs predicted-membership router.
Numbers: `proto_results.json`, `proto_table.md`, `existing_results_fig45.json`. Code: `pc_tests/cluster_explainer.py`, `pc_tests/cluster_explainer_existing.py`.

## New methods (dev-fit, calibration-scored, bank12/A40)
See `proto_table.md` for every row. Headlines:
- GMM k=12 on ResNet8x2 features (direct membership): gap -0.95 pp, 65% leave R101, saving 19.0% latency / 19.0% energy, lift +0.50 pp, not fallback. k=8: 6.8% saving, lift +0.17.
- Spectral (kNN out-of-sample): fallback at k=8/12 with kNN membership; logreg membership routes only ~21-23% for <1% saving (lift +0.6 to +0.9 pp, tiny).
- Correctness-profile clustering (bank12 / R101-only bits) with kNN or logreg predicted membership: fallback in every case (membership accuracy 58-66%). Perfect membership would save 53-58% - that uses calibration correctness, so it is a ceiling, not a result.
- Metric-embedding k=8: direct 24.1% saving, lift +2.13 pp (but membership 40-42% accurate when re-predicted; direct row uses the embedding itself).
- Old methods on bank12: semantic-7 2-4% saving; superclass20 5-16%; vis-hand/vis-r18in fallback or ~16% with lift <=0.44 pp (vis-hand ~0). ImageNet-R18 / hand feature cost is not charged beyond the 14% router.
- DINO / CLIP: only 100-class logits are saved (`pretrained_bank_v1`), no embeddings; `open_clip` and `umap` are not installed, so skipped.

## Reading
Membership is the bottleneck: ceiling gaps (fig5, error-pattern 67-72% vs ~18-33% actual) are large, and predicted membership recovers a fraction. Calibration lifts over random mix stay below ~1 pp except metric-embedding direct; none has been tested on bank12 test.
