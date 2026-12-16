# 30→50 context-only Transformer by width

Mean ± sample SD across seeds 42, 43 and 44. MSE uses channels standardized with training statistics. [Individual runs](metrics.csv) · [Full precision](summary.csv)

## Fit at selection and at the final update

Training MSE covers all 318,303 windows. Validation MSE covers all 14,414 windows. The selected checkpoint minimizes a validation score that gives equal weight to standardized, raw and per-position MSE relative to persistence. Lower is better.

| Width | Parameters | Train MSE · selected | Train MSE · final | Validation MSE · selected | Validation MSE · final | Score · selected | Score · final |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 48 | 36,828 | 0.0084412 ± 0.00063155 | 0.0073238 ± 1.568e-05 | 0.026063 ± 0.001741 | 0.028134 ± 0.0030549 | 0.4503 ± 0.057684 | 0.48072 ± 0.077392 |
| 96 | 132,060 | 0.0081447 ± 0.0014272 | 0.0059335 ± 1.912e-05 | 0.029887 ± 0.0019751 | 0.03883 ± 0.011057 | 0.44345 ± 0.044081 | 0.50266 ± 0.069731 |
| 192 | 502,236 | 0.0090018 ± 0.00088619 | 0.0050429 ± 2.130e-05 | 0.027362 ± 0.0026073 | 0.040496 ± 0.00476 | 0.46803 ± 0.01721 | 0.57655 ± 0.06613 |

## Transfer at the selected checkpoint

Skill measures the percentage reduction in MSE against repeating the last reading. Change MSE, RMS ratio and cosine compare successive changes at frames 11–50. An RMS ratio of 1 indicates matching movement amplitude. Higher cosine means better alignment of simultaneous changes.

### A · Unseen positions on familiar objects · 44,246 windows

| Width | Parameters | MSE | Frame 50 MSE | Skill (%) | Change MSE | RMS ratio | Cosine |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 48 | 36,828 | 0.017124 ± 0.00084822 | 0.036615 ± 0.0030087 | 42.80 ± 2.83 | 0.0011462 ± 8.448e-07 | 0.12454 ± 0.0034067 | 0.10453 ± 0.0034483 |
| 96 | 132,060 | 0.018195 ± 0.00050418 | 0.039936 ± 0.00056619 | 39.22 ± 1.68 | 0.0011484 ± 5.572e-07 | 0.12871 ± 0.0017588 | 0.098199 ± 0.0018784 |
| 192 | 502,236 | 0.019461 ± 0.00073618 | 0.042063 ± 0.0016528 | 34.99 ± 2.46 | 0.0011494 ± 5.109e-07 | 0.12725 ± 0.0029637 | 0.094361 ± 0.0019529 |

### B · Unseen duct tape at familiar poses · 50,827 windows

| Width | Parameters | MSE | Frame 50 MSE | Skill (%) | Change MSE | RMS ratio | Cosine |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 48 | 36,828 | 0.0050644 ± 0.00035328 | 0.014781 ± 0.00081404 | 56.02 ± 3.07 | 0.000882 ± 2.438e-07 | 0.10988 ± 0.0017912 | 0.091141 ± 0.0014171 |
| 96 | 132,060 | 0.0050393 ± 0.00037777 | 0.014661 ± 0.0010598 | 56.24 ± 3.28 | 0.00088269 ± 6.055e-07 | 0.1189 ± 0.0049036 | 0.089624 ± 0.0033183 |
| 192 | 502,236 | 0.0049422 ± 0.00015026 | 0.014592 ± 0.00051238 | 57.08 ± 1.30 | 0.00088297 ± 3.859e-07 | 0.11317 ± 0.0011855 | 0.08689 ± 0.0020977 |
