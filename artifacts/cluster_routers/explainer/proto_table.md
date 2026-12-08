| clustering | membership used | cal gap (pp) | share leaving R101 | saving, A40 latency | saving, A40 energy | lift over random mix (pp) |
|---|---|---|---|---|---|---|
| semantic-7 | perfect (ceiling; uses labels/correctness) | -0.20 | 35% | 4.3% | 4.3% | +0.65 |
| semantic-7 | predicted, logreg on ResNet8x2 | -0.30 | 34% | 3.7% | 3.7% | +0.52 |
| semantic-7 | predicted, kNN-25 on ResNet8x2 | -0.45 | 31% | 2.3% | 2.3% | +0.32 |
| superclass20 | perfect (ceiling; uses labels/correctness) | -1.00 | 70% | 20.9% | 22.0% | +0.86 |
| superclass20 | predicted, logreg on ResNet8x2 | -1.00 | 59% | 16.3% | 17.3% | +0.67 |
| superclass20 | predicted, kNN-25 on ResNet8x2 | -0.75 | 38% | 5.1% | 5.3% | +0.20 |
| vis-hand k=8 | direct (feature-computed) | -0.80 | 66% | 15.9% | 15.2% | +0.02 |
| vis-r18in k=8 | direct (feature-computed) | -0.70 | 61% | 16.2% | 15.9% | +0.44 |
| error-pattern k=8 | perfect (ceiling; uses labels/correctness) | +0.00 | 100% | 56.6% | 63.2% | +7.72 |
| error-pattern k=8 | predicted, logreg on ResNet8x2 | fallback to R101 | | | |  |
| error-pattern k=8 | predicted, kNN-25 on ResNet8x2 | fallback to R101 | | | |  |
| GMM k=8 (ResNet8x2) | direct (feature-computed) | -0.90 | 40% | 6.8% | 7.1% | +0.17 |
| GMM k=12 (ResNet8x2) | direct (feature-computed) | -0.95 | 65% | 19.0% | 19.0% | +0.50 |
| spectral k=8 (ResNet8x2) | direct (feature-computed) | fallback to R101 | | | |  |
| spectral k=12 (ResNet8x2) | direct (feature-computed) | fallback to R101 | | | |  |
| bank12-correctness km k=8 | perfect (ceiling; uses labels/correctness) | +0.00 | 100% | 56.6% | 63.2% | +7.72 |
| bank12-correctness km k=8 | predicted, logreg on ResNet8x2 | fallback to R101 | | | |  |
| bank12-correctness km k=8 | predicted, kNN-25 on ResNet8x2 | fallback to R101 | | | |  |
| bank12-correctness km k=12 | perfect (ceiling; uses labels/correctness) | +1.15 | 100% | 57.6% | 64.8% | +9.25 |
| bank12-correctness km k=12 | predicted, logreg on ResNet8x2 | fallback to R101 | | | |  |
| bank12-correctness km k=12 | predicted, kNN-25 on ResNet8x2 | fallback to R101 | | | |  |
| R101-correctness km k=8 | perfect (ceiling; uses labels/correctness) | +1.55 | 96% | 53.2% | 60.0% | +8.85 |
| R101-correctness km k=8 | predicted, logreg on ResNet8x2 | fallback to R101 | | | |  |
| R101-correctness km k=8 | predicted, kNN-25 on ResNet8x2 | fallback to R101 | | | |  |
| metric-embedding k=8 | direct (feature-computed) | -0.70 | 68% | 24.1% | 25.8% | +2.13 |