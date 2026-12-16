# All 24 fixed windows · 30→50

Each chart compares Original 1M, width 48 and T1 + T3 for seed 42. Click a window ID to see the original XYZ readings and all three forecasts.

Scores average 150 squared errors per window across 50 frames and the displayed taxel’s three axes, each scaled by its training standard deviation. Bold marks the lowest MSE. These examples illustrate individual forecasts. They do not estimate performance over the full test sets.

[Fixed windows](../../video_results/examples.json) · [Scores](metrics.csv) · [Raw trajectories](trajectories.csv)

## New positions

1M beat width 48 on **8 of 12** windows and T1 + T3 on **8 of 12**.

| Window | Surface or object | Motion | Taxel | 1M | Width 48 | T1 + T3 |
|---|---|---|---:|---:|---:|---:|
| [A01](positions/A01.png) | Bare wood | low | 5 | 0.00070901 | 0.0010999 | **0.00055344** |
| [A02](positions/A02.png) | Baking paper on wood | low | 10 | 0.0090926 | **0.0085199** | 0.014448 |
| [A03](positions/A03.png) | Bare wood | low | 11 | **0.00010399** | 0.00011229 | 0.00013123 |
| [A04](positions/A04.png) | Baking paper on wood | low | 13 | 0.00015059 | 0.00017347 | **9.7186e-05** |
| [A05](positions/A05.png) | Bare wood | typical | 7 | 0.0017993 | **0.0013483** | 0.011634 |
| [A06](positions/A06.png) | Pringles can | typical | 24 | 0.035465 | 0.033665 | **0.026307** |
| [A07](positions/A07.png) | Baking paper on wood | typical | 1 | **0.0039646** | 0.0051532 | 0.0050995 |
| [A08](positions/A08.png) | Pringles can | typical | 18 | **4.2059** | 5.6837 | 7.4544 |
| [A09](positions/A09.png) | Bare wood | high | 12 | **0.081345** | 0.08369 | 0.12703 |
| [A10](positions/A10.png) | Coke can | high | 18 | **28.068** | 34.26 | 28.626 |
| [A11](positions/A11.png) | Baking paper on wood | high | 17 | **0.0053864** | 0.012453 | 0.018126 |
| [A12](positions/A12.png) | Brush | high | 6 | 0.447 | **0.26372** | 0.44483 |

## Unseen material

1M beat width 48 on **10 of 12** windows and T1 + T3 on **7 of 12**.

| Window | Surface or object | Motion | Taxel | 1M | Width 48 | T1 + T3 |
|---|---|---|---:|---:|---:|---:|
| [B01](tape/B01.png) | Duct tape on wood | low | 15 | 0.0025019 | 0.0045605 | **0.0023703** |
| [B02](tape/B02.png) | Duct tape on wood | low | 3 | 0.13457 | 0.14488 | **0.12124** |
| [B03](tape/B03.png) | Duct tape on wood | low | 8 | **0.0020445** | 0.0020864 | 0.0033663 |
| [B04](tape/B04.png) | Duct tape on wood | low | 4 | **9.0089e-05** | 0.00021116 | 0.00031142 |
| [B05](tape/B05.png) | Duct tape on wood | typical | 7 | **8.9472e-05** | 0.00018865 | 0.0050052 |
| [B06](tape/B06.png) | Duct tape on wood | typical | 11 | 0.001289 | 0.0030665 | **0.0012076** |
| [B07](tape/B07.png) | Duct tape on wood | typical | 16 | **0.003061** | 0.0042204 | 0.006353 |
| [B08](tape/B08.png) | Duct tape on wood | typical | 13 | **0.010025** | 0.010324 | 0.016913 |
| [B09](tape/B09.png) | Duct tape on wood | high | 7 | 0.010695 | **0.01063** | 0.010637 |
| [B10](tape/B10.png) | Duct tape on wood | high | 17 | 0.042319 | **0.034545** | 0.037778 |
| [B11](tape/B11.png) | Duct tape on wood | high | 20 | **0.018324** | 0.021232 | 0.047082 |
| [B12](tape/B12.png) | Duct tape on wood | high | 9 | **0.0068149** | 0.0068328 | 0.024738 |
