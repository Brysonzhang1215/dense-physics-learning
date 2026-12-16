# 30→50 forecasts by test

Mean ± sample SD across seeds 42, 43 and 44. Errors use channels standardized with training statistics. Skill is the percentage reduction in MSE against repeating the last observation.

Change MSE, cosine and RMS ratio compare consecutive changes at frames 11–50. Lower change MSE and higher cosine are better. An RMS ratio of 1 means predicted and observed changes have the same RMS amplitude.

[Individual seeds](metrics.csv) · [Full precision](summary.csv)

## A · Unseen positions on familiar objects · 44,246 windows

| Arm | MSE | Frame 50 MSE | Skill (%) | Change MSE | Cosine | RMS ratio |
|---|---:|---:|---:|---:|---:|---:|
| Baseline | 0.018477 ± 0.0027035 | 0.039333 ± 0.0045595 | 38.28 ± 9.03 | 0.0011473 ± 1.431e-06 | 0.1014 ± 0.0034521 | 0.12527 ± 0.0068444 |
| Context only | 0.01791 ± 0.0016134 | 0.038928 ± 0.0051661 | 40.17 ± 5.39 | 0.0011476 ± 2.145e-06 | 0.09953 ± 0.0079925 | 0.1237 ± 0.0037404 |
| Multi-scale loss only | 0.018098 ± 0.00052107 | 0.03947 ± 0.0014563 | 39.55 ± 1.74 | 0.0011495 ± 1.583e-06 | 0.095096 ± 0.0057897 | 0.131 ± 0.0050074 |
| Combined | 0.018111 ± 0.00089465 | 0.04006 ± 0.0023321 | 39.50 ± 2.99 | 0.0011492 ± 2.185e-06 | 0.094923 ± 0.0080989 | 0.12691 ± 0.0024743 |

## B · Unseen duct tape at familiar poses · 50,827 windows

| Arm | MSE | Frame 50 MSE | Skill (%) | Change MSE | Cosine | RMS ratio |
|---|---:|---:|---:|---:|---:|---:|
| Baseline | 0.0052232 ± 0.00034228 | 0.01531 ± 0.00081702 | 54.64 ± 2.97 | 0.00088272 ± 4.515e-07 | 0.087205 ± 0.0030669 | 0.10885 ± 0.0041195 |
| Context only | 0.005016 ± 0.00027009 | 0.014861 ± 0.00095195 | 56.44 ± 2.35 | 0.00088261 ± 1.258e-06 | 0.087393 ± 0.0074625 | 0.10742 ± 0.0043252 |
| Multi-scale loss only | 0.0050343 ± 0.00015376 | 0.014976 ± 0.0003773 | 56.28 ± 1.34 | 0.00088413 ± 9.814e-07 | 0.082236 ± 0.0047603 | 0.11704 ± 0.00023771 |
| Combined | 0.0052732 ± 0.00022133 | 0.015442 ± 0.00072943 | 54.21 ± 1.92 | 0.00088378 ± 1.404e-06 | 0.083099 ± 0.0079099 | 0.1144 ± 0.0037223 |
