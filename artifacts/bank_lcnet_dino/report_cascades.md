
# Baseline: cascades (run a bank model first; not before-inference routing)

Per-image cascade: cheap model on the request, the least-confident images rerun as one sub-batch on the escalation model (both passes charged; sub-batch cost interpolated between A40 table points, an estimate). Batch rerun: one model per request, uncertain requests rerun whole on the escalation model. Cheap first: MNv3-L / LCNet-075 / MViT-S; escalation: R101 / DINO-RN50 (whatever the bank holds). Same lock (cal 2k, 1 pp), test follow-up, random-mix control (same number escalated, at random).

Cells: C = cascade lock (test gap vs ref pp / saving vs best fixed %, lift vs random mix pp); F = fallback to the fixed model named.

## Cascades, reference R101, latency

| bank | cascade | B1 | B8 | B16 | B32 | B64 | B128 |
|---|---|---|---|---|---|---|---|
| bank9 | per-image | C -1.27 / +49.4%, +1.50 | C -1.27 / +33.6%, +1.32 | C -1.27 / +32.7%, +1.41 | C -1.27 / +38.2%, +1.45 | C -1.27 / +47.9%, +1.46 | C +0.26 / +56.8%, +2.83 |
| bank9 | batch rerun | – | C -1.75 / +32.6%, +0.50 | C -1.09 / +36.9%, +1.00 | C -1.89 / +24.8%, +0.30 | C -1.72 / +17.8%, +0.34 | C -1.12 / +24.7%, +0.41 |
| bank10 | per-image | C +0.14 / +51.4%, +5.06 | C -1.27 / +33.6%, +1.32 | C -1.27 / +32.7%, +1.41 | C +0.14 / +40.7%, +4.67 | C +0.14 / +57.5%, +4.69 | C +0.14 / +61.5%, +4.81 |
| bank10 | batch rerun | – | C -1.75 / +32.6%, +0.50 | C -1.09 / +36.9%, +1.00 | C -1.89 / +24.8%, +0.30 | C -1.72 / +17.8%, +0.34 | C -1.12 / +24.7%, +0.41 |
| bank11 | per-image | C -0.59 / +32.3%, +4.03 | F DINO-RN50 | C +0.64 / +0.4%, +3.30 | C -0.59 / +36.9%, +3.86 | C -0.59 / +52.0%, +3.83 | C -0.59 / +56.0%, +3.92 |
| bank11 | batch rerun | – | C -0.82 / +2.6%, +1.30 | C -1.00 / +9.7%, +0.74 | C -1.16 / +13.5%, +0.55 | C -1.00 / +10.9%, +0.43 | C -1.52 / +19.6%, +0.31 |
| bank17 | per-image | C -0.59 / +32.3%, +4.03 | F DINO-RN50 | C +0.64 / +0.4%, +3.30 | C -0.59 / +36.9%, +3.86 | C -0.59 / +52.0%, +3.83 | C -0.59 / +56.0%, +3.92 |
| bank17 | batch rerun | – | C -0.82 / +2.6%, +1.30 | C -1.00 / +9.7%, +0.74 | C -1.16 / +13.5%, +0.55 | C -1.00 / +10.9%, +0.43 | C -1.52 / +19.6%, +0.31 |

## Cascades, reference R101, energy

| bank | cascade | B1 | B8 | B16 | B32 | B64 | B128 |
|---|---|---|---|---|---|---|---|
| bank9 | per-image | C -1.27 / +58.8%, +1.50 | C -1.27 / +51.6%, +1.32 | C -1.27 / +51.3%, +1.41 | C -1.27 / +50.2%, +1.45 | C -1.27 / +54.4%, +1.46 | C +0.26 / +57.2%, +2.83 |
| bank9 | batch rerun | – | C -0.81 / +43.7%, +1.39 | C -1.09 / +44.8%, +1.00 | C -1.89 / +24.9%, +0.30 | C -1.72 / +17.9%, +0.34 | C -1.12 / +24.7%, +0.41 |
| bank10 | per-image | C -1.27 / +58.8%, +1.50 | C -1.27 / +51.6%, +1.32 | C -1.27 / +51.3%, +1.41 | C +0.14 / +49.5%, +4.67 | C +0.14 / +59.2%, +4.69 | C +0.14 / +61.6%, +4.81 |
| bank10 | batch rerun | – | C -0.81 / +43.7%, +1.39 | C -1.09 / +44.8%, +1.00 | C -1.89 / +24.9%, +0.30 | C -1.72 / +17.9%, +0.34 | C -1.12 / +24.7%, +0.41 |
| bank11 | per-image | C -0.59 / +43.5%, +4.03 | C -0.41 / +14.3%, +1.85 | C -0.59 / +26.9%, +3.74 | C -0.59 / +46.7%, +3.86 | C -0.59 / +54.5%, +3.83 | C -0.59 / +56.1%, +3.92 |
| bank11 | batch rerun | – | C -0.82 / +16.7%, +1.30 | C -1.00 / +22.7%, +0.74 | C -1.16 / +18.5%, +0.55 | C -1.00 / +10.8%, +0.43 | C -1.52 / +19.8%, +0.31 |
| bank17 | per-image | C -0.59 / +43.5%, +4.03 | C -0.41 / +14.3%, +1.85 | C -0.59 / +26.9%, +3.74 | C -0.59 / +46.7%, +3.86 | C -0.59 / +54.5%, +3.83 | C -0.59 / +56.1%, +3.92 |
| bank17 | batch rerun | – | C -0.82 / +16.7%, +1.30 | C -1.00 / +22.7%, +0.74 | C -1.16 / +18.5%, +0.55 | C -1.00 / +10.8%, +0.43 | C -1.52 / +19.8%, +0.31 |

## Cascades, reference DINO-RN50, latency

| bank | cascade | B1 | B8 | B16 | B32 | B64 | B128 |
|---|---|---|---|---|---|---|---|
| bank9 | per-image | F DINO-RN50 | F DINO-RN50 | F DINO-RN50 | F DINO-RN50 | C -0.30 / +13.2%, +2.77 | C -0.30 / +30.3%, +2.83 |
| bank9 | batch rerun | – | F DINO-RN50 | F DINO-RN50 | F DINO-RN50 | F DINO-RN50 | F DINO-RN50 |
| bank10 | per-image | C +0.01 / +2.0%, +5.20 | F DINO-RN50 | F DINO-RN50 | C +0.01 / +2.5%, +4.76 | C +0.02 / +24.6%, +4.83 | C -0.30 / +30.3%, +2.83 |
| bank10 | batch rerun | – | F DINO-RN50 | F DINO-RN50 | F DINO-RN50 | F DINO-RN50 | F DINO-RN50 |
| bank11 | per-image | C -0.68 / +27.4%, +4.18 | F DINO-RN50 | C +0.08 / +0.4%, +3.30 | C -0.68 / +35.6%, +3.99 | C -0.68 / +47.6%, +3.97 | C -0.68 / +51.1%, +4.05 |
| bank11 | batch rerun | – | F DINO-RN50 | F DINO-RN50 | F DINO-RN50 | C -1.13 / +5.1%, +0.37 | F DINO-RN50 |
| bank17 | per-image | C -0.68 / +27.4%, +4.18 | F DINO-RN50 | C +0.08 / +0.4%, +3.30 | C -0.68 / +35.6%, +3.99 | C -0.68 / +47.6%, +3.97 | C -0.68 / +51.1%, +4.05 |
| bank17 | batch rerun | – | F DINO-RN50 | F DINO-RN50 | F DINO-RN50 | C -1.13 / +5.1%, +0.37 | F DINO-RN50 |

## Cascades, reference DINO-RN50, energy

| bank | cascade | B1 | B8 | B16 | B32 | B64 | B128 |
|---|---|---|---|---|---|---|---|
| bank9 | per-image | C -0.30 / +15.9%, +2.81 | F DINO-RN50 | F DINO-RN50 | C -0.30 / +1.9%, +2.77 | C -0.30 / +20.2%, +2.77 | C -0.30 / +30.9%, +2.83 |
| bank9 | batch rerun | – | F DINO-RN50 | F DINO-RN50 | F DINO-RN50 | F DINO-RN50 | F DINO-RN50 |
| bank10 | per-image | C -0.30 / +15.9%, +2.81 | F DINO-RN50 | F DINO-RN50 | C +0.01 / +13.6%, +4.76 | C +0.02 / +27.0%, +4.83 | C -0.30 / +30.9%, +2.83 |
| bank10 | batch rerun | – | F DINO-RN50 | F DINO-RN50 | F DINO-RN50 | F DINO-RN50 | F DINO-RN50 |
| bank11 | per-image | C -0.68 / +38.5%, +4.18 | C -0.68 / +3.6%, +3.55 | C -0.68 / +23.8%, +3.85 | C -0.68 / +43.7%, +3.99 | C -0.68 / +49.9%, +3.97 | C -0.68 / +51.2%, +4.05 |
| bank11 | batch rerun | – | C -0.87 / +6.7%, +1.15 | C -0.92 / +7.0%, +0.83 | C -0.88 / +3.8%, +0.42 | C -1.13 / +7.3%, +0.37 | F DINO-RN50 |
| bank17 | per-image | C -0.68 / +38.5%, +4.18 | C -0.68 / +3.6%, +3.55 | C -0.68 / +23.8%, +3.85 | C -0.68 / +43.7%, +3.99 | C -0.68 / +49.9%, +3.97 | C -0.68 / +51.2%, +4.05 |
| bank17 | batch rerun | – | C -0.87 / +6.7%, +1.15 | C -0.92 / +7.0%, +0.83 | C -0.88 / +3.8%, +0.42 | C -1.13 / +7.3%, +0.37 | F DINO-RN50 |

## Cascade locks (detail)

| ref | obj | bank | B | cascade | setting | escalated (test) | test gap vs R101 | vs DINO | saving vs ref % | saving vs best fixed % | lift vs random pp [draw range] |
|---|---|---|---|---|---|---|---|---|---|---|---|
| DINO-RN50 | energy | bank10 | 1 | image | MNv3-L->R101 esc~0.10 | 10% | +0.26 | -0.30 | +15.9 | +15.9 (DINO-RN50) | +2.81 [+2.81, +2.81] |
| DINO-RN50 | energy | bank10 | 32 | image | LCNet-075->R101 esc~0.30 | 31% | +0.57 | +0.01 | +13.6 | +13.6 (DINO-RN50) | +4.76 [+4.43, +5.04] |
| DINO-RN50 | energy | bank10 | 64 | image | LCNet-075->R101 esc~0.30 | 31% | +0.57 | +0.02 | +27.0 | +27.0 (DINO-RN50) | +4.83 [+4.48, +5.15] |
| DINO-RN50 | energy | bank10 | 128 | image | MNv3-L->R101 esc~0.10 | 10% | +0.26 | -0.30 | +30.9 | +30.9 (DINO-RN50) | +2.83 [+2.66, +3.01] |
| DINO-RN50 | energy | bank11 | 1 | image | LCNet-075->DINO-RN50 esc~0.30 | 31% | -0.12 | -0.68 | +38.5 | +38.5 (DINO-RN50) | +4.18 [+4.18, +4.18] |
| DINO-RN50 | energy | bank11 | 8 | batch | LCNet-075->DINO-RN50 esc~0.70 | 71% | -0.31 | -0.87 | +6.7 | +6.7 (DINO-RN50) | +1.15 [+0.82, +1.51] |
| DINO-RN50 | energy | bank11 | 8 | image | LCNet-075->DINO-RN50 esc~0.30 | 31% | -0.12 | -0.68 | +3.6 | +3.6 (DINO-RN50) | +3.55 [+3.18, +3.89] |
| DINO-RN50 | energy | bank11 | 16 | batch | MNv3-L->DINO-RN50 esc~0.45 | 49% | -0.36 | -0.92 | +7.0 | +7.0 (DINO-RN50) | +0.83 [+0.36, +1.17] |
| DINO-RN50 | energy | bank11 | 16 | image | LCNet-075->DINO-RN50 esc~0.30 | 31% | -0.12 | -0.68 | +23.8 | +23.8 (DINO-RN50) | +3.85 [+3.41, +4.20] |
| DINO-RN50 | energy | bank11 | 32 | batch | LCNet-075->DINO-RN50 esc~0.80 | 81% | -0.32 | -0.88 | +3.8 | +3.8 (DINO-RN50) | +0.42 [+0.04, +0.77] |
| DINO-RN50 | energy | bank11 | 32 | image | LCNet-075->DINO-RN50 esc~0.30 | 31% | -0.12 | -0.68 | +43.7 | +43.7 (DINO-RN50) | +3.99 [+3.75, +4.24] |
| DINO-RN50 | energy | bank11 | 64 | batch | LCNet-075->DINO-RN50 esc~0.75 | 78% | -0.58 | -1.13 | +7.3 | +7.3 (DINO-RN50) | +0.37 [+0.01, +0.75] |
| DINO-RN50 | energy | bank11 | 64 | image | LCNet-075->DINO-RN50 esc~0.30 | 31% | -0.13 | -0.68 | +49.9 | +49.9 (DINO-RN50) | +3.97 [+3.72, +4.25] |
| DINO-RN50 | energy | bank11 | 128 | image | LCNet-075->DINO-RN50 esc~0.30 | 31% | -0.12 | -0.68 | +51.2 | +51.2 (DINO-RN50) | +4.05 [+3.69, +4.34] |
| DINO-RN50 | energy | bank17 | 1 | image | LCNet-075->DINO-RN50 esc~0.30 | 31% | -0.12 | -0.68 | +38.5 | +38.5 (DINO-RN50) | +4.18 [+4.18, +4.18] |
| DINO-RN50 | energy | bank17 | 8 | batch | LCNet-075->DINO-RN50 esc~0.70 | 71% | -0.31 | -0.87 | +6.7 | +6.7 (DINO-RN50) | +1.15 [+0.82, +1.51] |
| DINO-RN50 | energy | bank17 | 8 | image | LCNet-075->DINO-RN50 esc~0.30 | 31% | -0.12 | -0.68 | +3.6 | +3.6 (DINO-RN50) | +3.55 [+3.18, +3.89] |
| DINO-RN50 | energy | bank17 | 16 | batch | MNv3-L->DINO-RN50 esc~0.45 | 49% | -0.36 | -0.92 | +7.0 | +7.0 (DINO-RN50) | +0.83 [+0.36, +1.17] |
| DINO-RN50 | energy | bank17 | 16 | image | LCNet-075->DINO-RN50 esc~0.30 | 31% | -0.12 | -0.68 | +23.8 | +23.8 (DINO-RN50) | +3.85 [+3.41, +4.20] |
| DINO-RN50 | energy | bank17 | 32 | batch | LCNet-075->DINO-RN50 esc~0.80 | 81% | -0.32 | -0.88 | +3.8 | +3.8 (DINO-RN50) | +0.42 [+0.04, +0.77] |
| DINO-RN50 | energy | bank17 | 32 | image | LCNet-075->DINO-RN50 esc~0.30 | 31% | -0.12 | -0.68 | +43.7 | +43.7 (DINO-RN50) | +3.99 [+3.75, +4.24] |
| DINO-RN50 | energy | bank17 | 64 | batch | LCNet-075->DINO-RN50 esc~0.75 | 78% | -0.58 | -1.13 | +7.3 | +7.3 (DINO-RN50) | +0.37 [+0.01, +0.75] |
| DINO-RN50 | energy | bank17 | 64 | image | LCNet-075->DINO-RN50 esc~0.30 | 31% | -0.13 | -0.68 | +49.9 | +49.9 (DINO-RN50) | +3.97 [+3.72, +4.25] |
| DINO-RN50 | energy | bank17 | 128 | image | LCNet-075->DINO-RN50 esc~0.30 | 31% | -0.12 | -0.68 | +51.2 | +51.2 (DINO-RN50) | +4.05 [+3.69, +4.34] |
| DINO-RN50 | energy | bank9 | 1 | image | MNv3-L->R101 esc~0.10 | 10% | +0.26 | -0.30 | +15.9 | +15.9 (DINO-RN50) | +2.81 [+2.81, +2.81] |
| DINO-RN50 | energy | bank9 | 32 | image | MNv3-L->R101 esc~0.10 | 10% | +0.26 | -0.30 | +1.9 | +1.9 (DINO-RN50) | +2.77 [+2.59, +3.07] |
| DINO-RN50 | energy | bank9 | 64 | image | MNv3-L->R101 esc~0.10 | 10% | +0.26 | -0.30 | +20.2 | +20.2 (DINO-RN50) | +2.77 [+2.54, +2.99] |
| DINO-RN50 | energy | bank9 | 128 | image | MNv3-L->R101 esc~0.10 | 10% | +0.26 | -0.30 | +30.9 | +30.9 (DINO-RN50) | +2.83 [+2.66, +3.01] |
| DINO-RN50 | latency | bank10 | 1 | image | LCNet-075->R101 esc~0.30 | 31% | +0.57 | +0.01 | +2.0 | +2.0 (DINO-RN50) | +5.20 [+5.20, +5.20] |
| DINO-RN50 | latency | bank10 | 32 | image | LCNet-075->R101 esc~0.30 | 31% | +0.57 | +0.01 | +2.5 | +2.5 (DINO-RN50) | +4.76 [+4.43, +5.04] |
| DINO-RN50 | latency | bank10 | 64 | image | LCNet-075->R101 esc~0.30 | 31% | +0.57 | +0.02 | +24.6 | +24.6 (DINO-RN50) | +4.83 [+4.48, +5.15] |
| DINO-RN50 | latency | bank10 | 128 | image | MNv3-L->R101 esc~0.10 | 10% | +0.26 | -0.30 | +30.3 | +30.3 (DINO-RN50) | +2.83 [+2.66, +3.01] |
| DINO-RN50 | latency | bank11 | 1 | image | LCNet-075->DINO-RN50 esc~0.30 | 31% | -0.12 | -0.68 | +27.4 | +27.4 (DINO-RN50) | +4.18 [+4.18, +4.18] |
| DINO-RN50 | latency | bank11 | 16 | image | LCNet-075->DINO-RN50 esc~0.50 | 50% | +0.64 | +0.08 | +0.4 | +0.4 (DINO-RN50) | +3.30 [+2.97, +3.71] |
| DINO-RN50 | latency | bank11 | 32 | image | LCNet-075->DINO-RN50 esc~0.30 | 31% | -0.12 | -0.68 | +35.6 | +35.6 (DINO-RN50) | +3.99 [+3.75, +4.24] |
| DINO-RN50 | latency | bank11 | 64 | batch | LCNet-075->DINO-RN50 esc~0.75 | 78% | -0.58 | -1.13 | +5.1 | +5.1 (DINO-RN50) | +0.37 [+0.01, +0.75] |
| DINO-RN50 | latency | bank11 | 64 | image | LCNet-075->DINO-RN50 esc~0.30 | 31% | -0.13 | -0.68 | +47.6 | +47.6 (DINO-RN50) | +3.97 [+3.72, +4.25] |
| DINO-RN50 | latency | bank11 | 128 | image | LCNet-075->DINO-RN50 esc~0.30 | 31% | -0.12 | -0.68 | +51.1 | +51.1 (DINO-RN50) | +4.05 [+3.69, +4.34] |
| DINO-RN50 | latency | bank17 | 1 | image | LCNet-075->DINO-RN50 esc~0.30 | 31% | -0.12 | -0.68 | +27.4 | +27.4 (DINO-RN50) | +4.18 [+4.18, +4.18] |
| DINO-RN50 | latency | bank17 | 16 | image | LCNet-075->DINO-RN50 esc~0.50 | 50% | +0.64 | +0.08 | +0.4 | +0.4 (DINO-RN50) | +3.30 [+2.97, +3.71] |
| DINO-RN50 | latency | bank17 | 32 | image | LCNet-075->DINO-RN50 esc~0.30 | 31% | -0.12 | -0.68 | +35.6 | +35.6 (DINO-RN50) | +3.99 [+3.75, +4.24] |
| DINO-RN50 | latency | bank17 | 64 | batch | LCNet-075->DINO-RN50 esc~0.75 | 78% | -0.58 | -1.13 | +5.1 | +5.1 (DINO-RN50) | +0.37 [+0.01, +0.75] |
| DINO-RN50 | latency | bank17 | 64 | image | LCNet-075->DINO-RN50 esc~0.30 | 31% | -0.13 | -0.68 | +47.6 | +47.6 (DINO-RN50) | +3.97 [+3.72, +4.25] |
| DINO-RN50 | latency | bank17 | 128 | image | LCNet-075->DINO-RN50 esc~0.30 | 31% | -0.12 | -0.68 | +51.1 | +51.1 (DINO-RN50) | +4.05 [+3.69, +4.34] |
| DINO-RN50 | latency | bank9 | 64 | image | MNv3-L->R101 esc~0.10 | 10% | +0.26 | -0.30 | +13.2 | +13.2 (DINO-RN50) | +2.77 [+2.54, +2.99] |
| DINO-RN50 | latency | bank9 | 128 | image | MNv3-L->R101 esc~0.10 | 10% | +0.26 | -0.30 | +30.3 | +30.3 (DINO-RN50) | +2.83 [+2.66, +3.01] |
| R101 | energy | bank10 | 1 | image | MNv3-L->R101 esc~0.05 | 5% | -1.27 | -1.83 | +58.8 | +58.8 (R101) | +1.50 [+1.50, +1.50] |
| R101 | energy | bank10 | 8 | batch | MNv3-L->R101 esc~0.25 | 27% | -0.81 | -1.37 | +43.7 | +43.7 (R101) | +1.39 [+1.08, +1.78] |
| R101 | energy | bank10 | 8 | image | MNv3-L->R101 esc~0.05 | 5% | -1.27 | -1.83 | +51.6 | +51.6 (R101) | +1.32 [+1.18, +1.45] |
| R101 | energy | bank10 | 16 | batch | MNv3-L->R101 esc~0.25 | 29% | -1.09 | -1.65 | +44.8 | +44.8 (R101) | +1.00 [+0.62, +1.46] |
| R101 | energy | bank10 | 16 | image | MNv3-L->R101 esc~0.05 | 5% | -1.27 | -1.83 | +51.3 | +51.3 (R101) | +1.41 [+1.17, +1.59] |
| R101 | energy | bank10 | 32 | batch | MViT-S->R101 esc~0.05 | 8% | -1.89 | -2.45 | +24.9 | +24.9 (R101) | +0.30 [-0.07, +0.58] |
| R101 | energy | bank10 | 32 | image | LCNet-075->R101 esc~0.25 | 26% | +0.14 | -0.42 | +49.5 | +49.5 (R101) | +4.67 [+4.25, +5.03] |
| R101 | energy | bank10 | 64 | batch | MViT-S->R101 esc~0.10 | 15% | -1.72 | -2.27 | +17.9 | +17.9 (R101) | +0.34 [+0.02, +0.69] |
| R101 | energy | bank10 | 64 | image | LCNet-075->R101 esc~0.25 | 26% | +0.14 | -0.41 | +59.2 | +59.2 (R101) | +4.69 [+4.29, +4.99] |
| R101 | energy | bank10 | 128 | batch | MNv3-L->R101 esc~0.35 | 47% | -1.12 | -1.68 | +24.7 | +24.7 (R101) | +0.41 [+0.02, +0.90] |
| R101 | energy | bank10 | 128 | image | LCNet-075->R101 esc~0.25 | 26% | +0.14 | -0.42 | +61.6 | +61.6 (R101) | +4.81 [+4.37, +5.10] |
| R101 | energy | bank11 | 1 | image | LCNet-075->DINO-RN50 esc~0.25 | 26% | -0.59 | -1.15 | +68.8 | +43.5 (DINO-RN50) | +4.03 [+4.03, +4.03] |
| R101 | energy | bank11 | 8 | batch | LCNet-075->DINO-RN50 esc~0.60 | 61% | -0.82 | -1.38 | +52.7 | +16.7 (DINO-RN50) | +1.30 [+0.89, +1.64] |
| R101 | energy | bank11 | 8 | image | MNv3-L->DINO-RN50 esc~0.10 | 10% | -0.41 | -0.97 | +51.3 | +14.3 (DINO-RN50) | +1.85 [+1.59, +2.12] |
| R101 | energy | bank11 | 16 | batch | MNv3-L->DINO-RN50 esc~0.30 | 34% | -1.00 | -1.56 | +53.2 | +22.7 (DINO-RN50) | +0.74 [+0.40, +1.05] |
| R101 | energy | bank11 | 16 | image | LCNet-075->DINO-RN50 esc~0.25 | 26% | -0.59 | -1.15 | +55.8 | +26.9 (DINO-RN50) | +3.74 [+3.38, +4.02] |
| R101 | energy | bank11 | 32 | batch | LCNet-075->DINO-RN50 esc~0.65 | 67% | -1.16 | -1.72 | +49.9 | +18.5 (DINO-RN50) | +0.55 [+0.05, +0.99] |
| R101 | energy | bank11 | 32 | image | LCNet-075->DINO-RN50 esc~0.25 | 26% | -0.59 | -1.15 | +67.2 | +46.7 (DINO-RN50) | +3.86 [+3.56, +4.17] |
| R101 | energy | bank11 | 64 | batch | MNv3-L->DINO-RN50 esc~0.35 | 43% | -1.00 | -1.56 | +44.8 | +10.8 (DINO-RN50) | +0.43 [+0.14, +0.73] |
| R101 | energy | bank11 | 64 | image | LCNet-075->DINO-RN50 esc~0.25 | 26% | -0.59 | -1.15 | +71.8 | +54.5 (DINO-RN50) | +3.83 [+3.57, +4.08] |
| R101 | energy | bank11 | 128 | batch | LCNet-075->DINO-RN50 esc~0.60 | 65% | -1.52 | -2.08 | +50.4 | +19.8 (DINO-RN50) | +0.31 [-0.14, +0.76] |
| R101 | energy | bank11 | 128 | image | LCNet-075->DINO-RN50 esc~0.25 | 26% | -0.59 | -1.15 | +72.8 | +56.1 (DINO-RN50) | +3.92 [+3.52, +4.21] |
| R101 | energy | bank17 | 1 | image | LCNet-075->DINO-RN50 esc~0.25 | 26% | -0.59 | -1.15 | +68.8 | +43.5 (DINO-RN50) | +4.03 [+4.03, +4.03] |
| R101 | energy | bank17 | 8 | batch | LCNet-075->DINO-RN50 esc~0.60 | 61% | -0.82 | -1.38 | +52.7 | +16.7 (DINO-RN50) | +1.30 [+0.89, +1.64] |
| R101 | energy | bank17 | 8 | image | MNv3-L->DINO-RN50 esc~0.10 | 10% | -0.41 | -0.97 | +51.3 | +14.3 (DINO-RN50) | +1.85 [+1.59, +2.12] |
| R101 | energy | bank17 | 16 | batch | MNv3-L->DINO-RN50 esc~0.30 | 34% | -1.00 | -1.56 | +53.2 | +22.7 (DINO-RN50) | +0.74 [+0.40, +1.05] |
| R101 | energy | bank17 | 16 | image | LCNet-075->DINO-RN50 esc~0.25 | 26% | -0.59 | -1.15 | +55.8 | +26.9 (DINO-RN50) | +3.74 [+3.38, +4.02] |
| R101 | energy | bank17 | 32 | batch | LCNet-075->DINO-RN50 esc~0.65 | 67% | -1.16 | -1.72 | +49.9 | +18.5 (DINO-RN50) | +0.55 [+0.05, +0.99] |
| R101 | energy | bank17 | 32 | image | LCNet-075->DINO-RN50 esc~0.25 | 26% | -0.59 | -1.15 | +67.2 | +46.7 (DINO-RN50) | +3.86 [+3.56, +4.17] |
| R101 | energy | bank17 | 64 | batch | MNv3-L->DINO-RN50 esc~0.35 | 43% | -1.00 | -1.56 | +44.8 | +10.8 (DINO-RN50) | +0.43 [+0.14, +0.73] |
| R101 | energy | bank17 | 64 | image | LCNet-075->DINO-RN50 esc~0.25 | 26% | -0.59 | -1.15 | +71.8 | +54.5 (DINO-RN50) | +3.83 [+3.57, +4.08] |
| R101 | energy | bank17 | 128 | batch | LCNet-075->DINO-RN50 esc~0.60 | 65% | -1.52 | -2.08 | +50.4 | +19.8 (DINO-RN50) | +0.31 [-0.14, +0.76] |
| R101 | energy | bank17 | 128 | image | LCNet-075->DINO-RN50 esc~0.25 | 26% | -0.59 | -1.15 | +72.8 | +56.1 (DINO-RN50) | +3.92 [+3.52, +4.21] |
| R101 | energy | bank9 | 1 | image | MNv3-L->R101 esc~0.05 | 5% | -1.27 | -1.83 | +58.8 | +58.8 (R101) | +1.50 [+1.50, +1.50] |
| R101 | energy | bank9 | 8 | batch | MNv3-L->R101 esc~0.25 | 27% | -0.81 | -1.37 | +43.7 | +43.7 (R101) | +1.39 [+1.08, +1.78] |
| R101 | energy | bank9 | 8 | image | MNv3-L->R101 esc~0.05 | 5% | -1.27 | -1.83 | +51.6 | +51.6 (R101) | +1.32 [+1.18, +1.45] |
| R101 | energy | bank9 | 16 | batch | MNv3-L->R101 esc~0.25 | 29% | -1.09 | -1.65 | +44.8 | +44.8 (R101) | +1.00 [+0.62, +1.46] |
| R101 | energy | bank9 | 16 | image | MNv3-L->R101 esc~0.05 | 5% | -1.27 | -1.83 | +51.3 | +51.3 (R101) | +1.41 [+1.17, +1.59] |
| R101 | energy | bank9 | 32 | batch | MViT-S->R101 esc~0.05 | 8% | -1.89 | -2.45 | +24.9 | +24.9 (R101) | +0.30 [-0.07, +0.58] |
| R101 | energy | bank9 | 32 | image | MNv3-L->R101 esc~0.05 | 5% | -1.27 | -1.83 | +50.2 | +50.2 (R101) | +1.45 [+1.33, +1.59] |
| R101 | energy | bank9 | 64 | batch | MViT-S->R101 esc~0.10 | 15% | -1.72 | -2.27 | +17.9 | +17.9 (R101) | +0.34 [+0.02, +0.69] |
| R101 | energy | bank9 | 64 | image | MNv3-L->R101 esc~0.05 | 5% | -1.27 | -1.83 | +54.4 | +54.4 (R101) | +1.46 [+1.29, +1.60] |
| R101 | energy | bank9 | 128 | batch | MNv3-L->R101 esc~0.35 | 47% | -1.12 | -1.68 | +24.7 | +24.7 (R101) | +0.41 [+0.02, +0.90] |
| R101 | energy | bank9 | 128 | image | MNv3-L->R101 esc~0.10 | 10% | +0.26 | -0.30 | +57.2 | +57.2 (R101) | +2.83 [+2.66, +3.01] |
| R101 | latency | bank10 | 1 | image | LCNet-075->R101 esc~0.25 | 26% | +0.14 | -0.42 | +51.4 | +51.4 (R101) | +5.06 [+5.06, +5.06] |
| R101 | latency | bank10 | 8 | batch | MViT-S->R101 esc~0.05 | 6% | -1.75 | -2.31 | +32.6 | +32.6 (R101) | +0.50 [+0.24, +0.77] |
| R101 | latency | bank10 | 8 | image | MNv3-L->R101 esc~0.05 | 5% | -1.27 | -1.83 | +33.6 | +33.6 (R101) | +1.32 [+1.18, +1.45] |
| R101 | latency | bank10 | 16 | batch | MNv3-L->R101 esc~0.25 | 29% | -1.09 | -1.65 | +36.9 | +36.9 (R101) | +1.00 [+0.62, +1.46] |
| R101 | latency | bank10 | 16 | image | MNv3-L->R101 esc~0.05 | 5% | -1.27 | -1.83 | +32.7 | +32.7 (R101) | +1.41 [+1.17, +1.59] |
| R101 | latency | bank10 | 32 | batch | MViT-S->R101 esc~0.05 | 8% | -1.89 | -2.45 | +24.8 | +24.8 (R101) | +0.30 [-0.07, +0.58] |
| R101 | latency | bank10 | 32 | image | LCNet-075->R101 esc~0.25 | 26% | +0.14 | -0.42 | +40.7 | +40.7 (R101) | +4.67 [+4.25, +5.03] |
| R101 | latency | bank10 | 64 | batch | MViT-S->R101 esc~0.10 | 15% | -1.72 | -2.27 | +17.8 | +17.8 (R101) | +0.34 [+0.02, +0.69] |
| R101 | latency | bank10 | 64 | image | LCNet-075->R101 esc~0.25 | 26% | +0.14 | -0.41 | +57.5 | +57.5 (R101) | +4.69 [+4.29, +4.99] |
| R101 | latency | bank10 | 128 | batch | MNv3-L->R101 esc~0.35 | 47% | -1.12 | -1.68 | +24.7 | +24.7 (R101) | +0.41 [+0.02, +0.90] |
| R101 | latency | bank10 | 128 | image | LCNet-075->R101 esc~0.25 | 26% | +0.14 | -0.42 | +61.5 | +61.5 (R101) | +4.81 [+4.37, +5.10] |
| R101 | latency | bank11 | 1 | image | LCNet-075->DINO-RN50 esc~0.25 | 26% | -0.59 | -1.15 | +63.0 | +32.3 (DINO-RN50) | +4.03 [+4.03, +4.03] |
| R101 | latency | bank11 | 8 | batch | LCNet-075->DINO-RN50 esc~0.60 | 61% | -0.82 | -1.38 | +45.1 | +2.6 (DINO-RN50) | +1.30 [+0.89, +1.64] |
| R101 | latency | bank11 | 16 | batch | MNv3-L->DINO-RN50 esc~0.30 | 34% | -1.00 | -1.56 | +45.4 | +9.7 (DINO-RN50) | +0.74 [+0.40, +1.05] |
| R101 | latency | bank11 | 16 | image | LCNet-075->DINO-RN50 esc~0.50 | 50% | +0.64 | +0.08 | +39.8 | +0.4 (DINO-RN50) | +3.30 [+2.97, +3.71] |
| R101 | latency | bank11 | 32 | batch | LCNet-075->DINO-RN50 esc~0.65 | 67% | -1.16 | -1.72 | +46.8 | +13.5 (DINO-RN50) | +0.55 [+0.05, +0.99] |
| R101 | latency | bank11 | 32 | image | LCNet-075->DINO-RN50 esc~0.25 | 26% | -0.59 | -1.15 | +61.2 | +36.9 (DINO-RN50) | +3.86 [+3.56, +4.17] |
| R101 | latency | bank11 | 64 | batch | MNv3-L->DINO-RN50 esc~0.35 | 43% | -1.00 | -1.56 | +44.8 | +10.9 (DINO-RN50) | +0.43 [+0.14, +0.73] |
| R101 | latency | bank11 | 64 | image | LCNet-075->DINO-RN50 esc~0.25 | 26% | -0.59 | -1.15 | +70.3 | +52.0 (DINO-RN50) | +3.83 [+3.57, +4.08] |
| R101 | latency | bank11 | 128 | batch | LCNet-075->DINO-RN50 esc~0.60 | 65% | -1.52 | -2.08 | +50.1 | +19.6 (DINO-RN50) | +0.31 [-0.14, +0.76] |
| R101 | latency | bank11 | 128 | image | LCNet-075->DINO-RN50 esc~0.25 | 26% | -0.59 | -1.15 | +72.7 | +56.0 (DINO-RN50) | +3.92 [+3.52, +4.21] |
| R101 | latency | bank17 | 1 | image | LCNet-075->DINO-RN50 esc~0.25 | 26% | -0.59 | -1.15 | +63.0 | +32.3 (DINO-RN50) | +4.03 [+4.03, +4.03] |
| R101 | latency | bank17 | 8 | batch | LCNet-075->DINO-RN50 esc~0.60 | 61% | -0.82 | -1.38 | +45.1 | +2.6 (DINO-RN50) | +1.30 [+0.89, +1.64] |
| R101 | latency | bank17 | 16 | batch | MNv3-L->DINO-RN50 esc~0.30 | 34% | -1.00 | -1.56 | +45.4 | +9.7 (DINO-RN50) | +0.74 [+0.40, +1.05] |
| R101 | latency | bank17 | 16 | image | LCNet-075->DINO-RN50 esc~0.50 | 50% | +0.64 | +0.08 | +39.8 | +0.4 (DINO-RN50) | +3.30 [+2.97, +3.71] |
| R101 | latency | bank17 | 32 | batch | LCNet-075->DINO-RN50 esc~0.65 | 67% | -1.16 | -1.72 | +46.8 | +13.5 (DINO-RN50) | +0.55 [+0.05, +0.99] |
| R101 | latency | bank17 | 32 | image | LCNet-075->DINO-RN50 esc~0.25 | 26% | -0.59 | -1.15 | +61.2 | +36.9 (DINO-RN50) | +3.86 [+3.56, +4.17] |
| R101 | latency | bank17 | 64 | batch | MNv3-L->DINO-RN50 esc~0.35 | 43% | -1.00 | -1.56 | +44.8 | +10.9 (DINO-RN50) | +0.43 [+0.14, +0.73] |
| R101 | latency | bank17 | 64 | image | LCNet-075->DINO-RN50 esc~0.25 | 26% | -0.59 | -1.15 | +70.3 | +52.0 (DINO-RN50) | +3.83 [+3.57, +4.08] |
| R101 | latency | bank17 | 128 | batch | LCNet-075->DINO-RN50 esc~0.60 | 65% | -1.52 | -2.08 | +50.1 | +19.6 (DINO-RN50) | +0.31 [-0.14, +0.76] |
| R101 | latency | bank17 | 128 | image | LCNet-075->DINO-RN50 esc~0.25 | 26% | -0.59 | -1.15 | +72.7 | +56.0 (DINO-RN50) | +3.92 [+3.52, +4.21] |
| R101 | latency | bank9 | 1 | image | MNv3-L->R101 esc~0.05 | 5% | -1.27 | -1.83 | +49.4 | +49.4 (R101) | +1.50 [+1.50, +1.50] |
| R101 | latency | bank9 | 8 | batch | MViT-S->R101 esc~0.05 | 6% | -1.75 | -2.31 | +32.6 | +32.6 (R101) | +0.50 [+0.24, +0.77] |
| R101 | latency | bank9 | 8 | image | MNv3-L->R101 esc~0.05 | 5% | -1.27 | -1.83 | +33.6 | +33.6 (R101) | +1.32 [+1.18, +1.45] |
| R101 | latency | bank9 | 16 | batch | MNv3-L->R101 esc~0.25 | 29% | -1.09 | -1.65 | +36.9 | +36.9 (R101) | +1.00 [+0.62, +1.46] |
| R101 | latency | bank9 | 16 | image | MNv3-L->R101 esc~0.05 | 5% | -1.27 | -1.83 | +32.7 | +32.7 (R101) | +1.41 [+1.17, +1.59] |
| R101 | latency | bank9 | 32 | batch | MViT-S->R101 esc~0.05 | 8% | -1.89 | -2.45 | +24.8 | +24.8 (R101) | +0.30 [-0.07, +0.58] |
| R101 | latency | bank9 | 32 | image | MNv3-L->R101 esc~0.05 | 5% | -1.27 | -1.83 | +38.2 | +38.2 (R101) | +1.45 [+1.33, +1.59] |
| R101 | latency | bank9 | 64 | batch | MViT-S->R101 esc~0.10 | 15% | -1.72 | -2.27 | +17.8 | +17.8 (R101) | +0.34 [+0.02, +0.69] |
| R101 | latency | bank9 | 64 | image | MNv3-L->R101 esc~0.05 | 5% | -1.27 | -1.83 | +47.9 | +47.9 (R101) | +1.46 [+1.29, +1.60] |
| R101 | latency | bank9 | 128 | batch | MNv3-L->R101 esc~0.35 | 47% | -1.12 | -1.68 | +24.7 | +24.7 (R101) | +0.41 [+0.02, +0.90] |
| R101 | latency | bank9 | 128 | image | MNv3-L->R101 esc~0.10 | 10% | +0.26 | -0.30 | +56.8 | +56.8 (R101) | +2.83 [+2.66, +3.01] |
