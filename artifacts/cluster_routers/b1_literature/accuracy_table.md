# Accuracy table, 9-model bank, B1 (old PC cost model)

Accuracies in %. cal = router_calibration 2k (lock split), test = official 10k test (opened only after locking; follow-up, seen before). Reference = fixed ResNet101: cal 84.45, test 84.39. Gap = accuracy minus R101 (pp); CI = 95% image bootstrap. One row per (variant, lock rule): seed-42 lock, backbone/objective chosen as the routed seed-42 lock with the largest saving (FB = fixed R101, no routed lock; for those rows the last-but-one column shows what seeds 43/44 locked, as test gap (test acc, share leaving R101, saving)). 'test gap, seeds' = the same (backbone, objective) over seeds 42/43/44 ('FB' where that seed fell back).

## Fixed models

| model | cal acc | cal gap | test acc | test gap |
|---|---|---|---|---|
| R18 | 79.60 | -4.85 | 79.60 | -4.79 |
| R34 | 81.60 | -2.85 | 80.20 | -4.19 |
| R50 | 80.65 | -3.80 | 81.33 | -3.06 |
| R101 | 84.45 | +0.00 | 84.39 | +0.00 |
| MNv3-S | 70.35 | -14.10 | 71.25 | -13.14 |
| MNv3-L | 81.75 | -2.70 | 81.47 | -2.92 |
| EffB0 | 82.00 | -2.45 | 80.98 | -3.41 |
| Shuf | 75.45 | -9.00 | 75.77 | -8.62 |
| MViT-S | 83.15 | -1.30 | 82.02 | -2.37 |

## Routed variants

| variant | lock | bb | obj | cal acc | cal gap | test acc | test gap [CI] | leave R101 | saving (A40-share router) | test gap, seeds 42/43/44 | fallback |
|---|---|---|---|---|---|---|---|---|---|---|---|
| bin | b90 | r8w2 | lat | 84.45 | +0.00 | 84.39 | +0.00 | 0% | 0% | FB / -0.70 (acc 83.69, 55%, +3.5%) / -0.21 (acc 84.18, 53%, +7.9%) | FB at seed 42 |
| bin | b90+shrink | r8w2 | lat | 84.35 | -0.10 | 84.11 | -0.28 [-0.77, +0.19] | 61% | +9.4% | -0.28 / -1.10 / FB | no |
| bin | b95 | r8w2 | lat | 84.45 | +0.00 | 84.39 | +0.00 | 0% | 0% | FB / -0.70 (acc 83.69, 55%, +3.5%) / -0.05 (acc 84.34, 46%, +0.8%) | FB at seed 42 |
| bin | b95+shrink | r8w2 | lat | 84.45 | +0.00 | 84.39 | +0.00 | 0% | 0% | FB / -1.10 (acc 83.29, 70%, +24.2%) / FB | FB at seed 42 |
| bin | old | r8w2 | lat | 83.50 | -0.95 | 82.37 | -2.02 [-2.67, -1.35] | 82% | +31.2% | -2.02 / -1.61 / -1.24 | no |
| bin | old+shrink | r8w2 | lat | 83.45 | -1.00 | 82.24 | -2.15 [-2.82, -1.50] | 82% | +35.1% | -2.15 / -1.77 / -1.98 | no |
| knn10 | b90 | r8w2 | lat | 84.45 | +0.00 | 84.39 | +0.00 | 0% | 0% | FB / -0.84 (acc 83.55, 68%, +21.9%) / -0.51 (acc 83.88, 64%, +19.5%) | FB at seed 42 |
| knn10 | b90+shrink | r8w2 | lat | 84.45 | +0.00 | 84.39 | +0.00 | 0% | 0% | FB / -0.66 (acc 83.73, 62%, +14.7%) / -0.74 (acc 83.65, 65%, +18.8%) | FB at seed 42 |
| knn10 | b95 | r8w2 | lat | 84.45 | +0.00 | 84.39 | +0.00 | 0% | 0% | FB / FB / -0.46 (acc 83.93, 60%, +14.9%) | FB at seed 42 |
| knn10 | b95+shrink | r8w2 | lat | 84.45 | +0.00 | 84.39 | +0.00 | 0% | 0% | FB / FB / -0.47 (acc 83.92, 51%, -0.1%) | FB at seed 42 |
| knn10 | old | r8w2 | lat | 83.75 | -0.70 | 82.31 | -2.08 [-2.78, -1.43] | 81% | +37.3% | -2.08 / -1.60 / -2.37 | no |
| knn10 | old+shrink | r8w2 | lat | 83.50 | -0.95 | 82.10 | -2.29 [-2.99, -1.62] | 84% | +39.7% | -2.29 / -1.60 / -2.44 | no |
| knn30 | b90 | r8w2 | lat | 84.45 | +0.00 | 84.39 | +0.00 | 0% | 0% | FB / -1.22 (acc 83.17, 69%, +23.6%) / -0.62 (acc 83.77, 62%, +17.5%) | FB at seed 42 |
| knn30 | b90+shrink | r8w2 | lat | 84.45 | +0.00 | 84.39 | +0.00 | 0% | 0% | FB / -1.20 (acc 83.19, 71%, +25.7%) / -0.44 (acc 83.95, 59%, +11.8%) | FB at seed 42 |
| knn30 | b95 | r8w2 | lat | 84.45 | +0.00 | 84.39 | +0.00 | 0% | 0% | FB / -0.54 (acc 83.85, 59%, +11.8%) / -0.22 (acc 84.17, 54%, +7.2%) | FB at seed 42 |
| knn30 | b95+shrink | r8w2 | lat | 84.45 | +0.00 | 84.39 | +0.00 | 0% | 0% | FB / -0.51 (acc 83.88, 61%, +12.9%) / -0.13 (acc 84.26, 52%, +2.3%) | FB at seed 42 |
| knn30 | old | r8w2 | lat | 83.55 | -0.90 | 82.68 | -1.71 [-2.32, -1.09] | 76% | +31.5% | -1.71 / -1.93 / -1.59 | no |
| knn30 | old+shrink | r8w2 | lat | 83.45 | -1.00 | 82.69 | -1.70 [-2.31, -1.06] | 76% | +30.7% | -1.70 / -1.72 / -1.62 | no |
| lmargin | b90 | r8w2 | lat | 84.60 | +0.15 | 83.06 | -1.33 [-1.97, -0.74] | 73% | +19.1% | -1.33 / -0.36 / -0.64 | no |
| lmargin | b90+shrink | r8w2 | lat | 84.60 | +0.15 | 83.06 | -1.33 [-1.97, -0.74] | 73% | +19.1% | -1.33 / -0.36 / -0.67 | no |
| lmargin | b95 | r8w2 | lat | 84.55 | +0.10 | 84.04 | -0.35 [-0.86, +0.15] | 60% | +5.7% | -0.35 / -0.36 / -0.64 | no |
| lmargin | b95+shrink | r8w2 | lat | 84.55 | +0.10 | 84.04 | -0.35 [-0.86, +0.15] | 60% | +5.7% | -0.35 / -0.36 / +0.12 | no |
| lmargin | old | r8w2 | lat | 84.60 | +0.15 | 83.06 | -1.33 [-1.97, -0.74] | 73% | +19.1% | -1.33 / -1.58 / -1.39 | no |
| lmargin | old+shrink | r8w2 | lat | 84.60 | +0.15 | 83.06 | -1.33 [-1.97, -0.74] | 73% | +19.1% | -1.33 / -1.58 / -1.43 | no |
| pol-factor-exact | old | r8w2 | lat | 83.95 | -0.50 | 83.03 | -1.36 [-1.96, -0.79] | 74% | +26.6% | -1.36 / FB / -1.17 | no |
| pol-factor-reinforce | old | r8w2 | lat | 83.60 | -0.85 | 83.18 | -1.21 [-1.78, -0.60] | 68% | +23.5% | -1.21 / FB / -0.91 | no |
| pol-factor-st | old | r8w2 | lat | 84.10 | -0.35 | 82.89 | -1.50 [-2.10, -0.92] | 72% | +25.4% | -1.50 / FB / -1.08 | no |
| pol-plain-exact | old | r8w2 | ene | 84.10 | -0.35 | 82.98 | -1.41 [-1.93, -0.88] | 65% | +21.7% | -1.41 / FB / FB | no |
| pol-plain-reinforce | old | r8w2 | ene | 83.80 | -0.65 | 83.26 | -1.13 [-1.65, -0.59] | 64% | +20.0% | -1.13 / FB / FB | no |
| pol-plain-st | old | r8w2 | ene | 83.55 | -0.90 | 82.52 | -1.87 [-2.45, -1.28] | 70% | +27.9% | -1.87 / FB / FB | no |
| prob | b90 | - | - | 84.45 | +0.00 | 84.39 | +0.00 | 0% | 0% | - | FB (all seeds, backbones, objectives) |
| prob | b90+shrink | - | - | 84.45 | +0.00 | 84.39 | +0.00 | 0% | 0% | - | FB (all seeds, backbones, objectives) |
| prob | b95 | - | - | 84.45 | +0.00 | 84.39 | +0.00 | 0% | 0% | - | FB (all seeds, backbones, objectives) |
| prob | b95+shrink | - | - | 84.45 | +0.00 | 84.39 | +0.00 | 0% | 0% | - | FB (all seeds, backbones, objectives) |
| prob | old | - | - | 84.45 | +0.00 | 84.39 | +0.00 | 0% | 0% | - | FB (all seeds, backbones, objectives) |
| prob | old+shrink | r8w2 | lat | 83.55 | -0.90 | 82.31 | -2.08 [-2.76, -1.46] | 83% | +24.5% | -2.08 / FB / FB | no |
