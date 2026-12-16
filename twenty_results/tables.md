# 1M, 5M and 20M Channel Transformers

Mean ± sample SD over the same three seeds. Lower error is better. [Per seed](metrics.csv) · [Full precision](summary.csv) · [Paired changes](paired.csv)

## Training and validation

The tables use all 318,303 training windows and 14,414 validation windows. Each selected checkpoint minimizes the combined validation score for that run. All final checkpoints are at step 7,464.

| Model | Parameters | Train MSE · selected | Train MSE · final | Validation MSE · selected | Validation MSE · final | Score · selected | Score · final |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1M | 1,000,000 | 0.0081527 ± 0.0010737 | 0.004858 ± 3.146e-05 | 0.027191 ± 0.0038523 | 0.033112 ± 0.0035362 | 0.45532 ± 0.018049 | 0.55097 ± 0.08843 |
| 5M | 5,000,000 | 0.0077886 ± 0.0025385 | 0.0054167 ± 0.00018753 | 0.031282 ± 0.0066204 | 0.036483 ± 0.0036885 | 0.48931 ± 0.0069902 | 0.53054 ± 0.036377 |
| 20M | 20,000,000 | 0.008665 ± 0.0019122 | 0.006954 ± 0.00067931 | 0.026362 ± 0.0041472 | 0.031444 ± 0.0044372 | 0.51504 ± 0.026323 | 0.5487 ± 0.0259 |

## Validation at the selected checkpoints

The contribution of taxel 12 Y is its squared error divided by 72. The other column averages the remaining 71 channels. All 72 count toward selection.

| Model | Parameters | Raw RMSE | Taxel 12 Y contribution | Other 71 MSE |
|---:|---:|---:|---:|---:|
| 1M | 1,000,000 | 162.64 ± 5.615 | 0.019811 ± 0.0035909 | 0.0074843 ± 0.00030402 |
| 5M | 5,000,000 | 171.19 ± 9.8905 | 0.023467 ± 0.0065205 | 0.0079243 ± 0.00026776 |
| 20M | 20,000,000 | 186.6 ± 11.625 | 0.018097 ± 0.004363 | 0.0083814 ± 0.00078634 |

## A · Unseen positions on familiar objects · 44,246 windows

| Model | Parameters | MSE | Frame 50 MSE | Skill (%) | Change MSE | RMS ratio | Cosine |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1M | 1,000,000 | 0.019255 ± 0.0024985 | 0.041666 ± 0.0061846 | 35.68 ± 8.35 | 0.0011502 ± 2.660e-06 | 0.12727 ± 0.004116 | 0.091608 ± 0.01002 |
| 5M | 5,000,000 | 0.020537 ± 0.001077 | 0.041943 ± 0.001838 | 31.40 ± 3.60 | 0.0011511 ± 9.452e-07 | 0.15217 ± 0.016865 | 0.096948 ± 0.0069023 |
| 20M | 20,000,000 | 0.020848 ± 0.0016099 | 0.043265 ± 0.0034702 | 30.36 ± 5.38 | 0.0011505 ± 3.036e-06 | 0.13701 ± 0.0040525 | 0.093704 ± 0.009488 |

## B · Unseen duct tape at familiar poses · 50,827 windows

| Model | Parameters | MSE | Frame 50 MSE | Skill (%) | Change MSE | RMS ratio | Cosine |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1M | 1,000,000 | 0.0047769 ± 0.00026454 | 0.01421 ± 0.0006539 | 58.52 ± 2.30 | 0.00088289 ± 1.044e-06 | 0.11388 ± 0.0023943 | 0.087478 ± 0.004897 |
| 5M | 5,000,000 | 0.0047844 ± 0.00055935 | 0.014108 ± 0.0015914 | 58.45 ± 4.86 | 0.00088355 ± 2.446e-06 | 0.12359 ± 0.004188 | 0.086968 ± 0.011086 |
| 20M | 20,000,000 | 0.0050634 ± 0.00036908 | 0.014934 ± 0.0011154 | 56.03 ± 3.21 | 0.00088319 ± 1.018e-06 | 0.11813 ± 0.0092354 | 0.086984 ± 0.0068468 |

Skill is the percentage reduction in MSE versus holding the last reading fixed. Change MSE, RMS ratio and cosine compare consecutive frame changes at leads 11–50.
