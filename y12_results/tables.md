# 20M Transformer · 30 observed frames and 50 forecasts

Both models are scored on the same 71 outputs. The original used all 72 channels for training, checkpoint selection and input. The retrained model excluded sensor 12 Y throughout. Both retain sensor 12 X and Z.

Each cell shows the mean ± sample SD over seeds 42, 43 and 44 at the validation-selected checkpoints. MSE uses training-set standard deviations. Frame 50 is the last forecast.

[Individual runs](metrics.csv) · [Full precision](summary.csv) · [Paired reductions](paired.csv) · [Validation by frame](validation_by_lead.csv) · [Validation by sensor and axis](validation_by_channel.csv)

A positive paired reduction means the retrained model reduced the error relative to the original model with the same seed.

## Training and validation

Scores cover 318,303 training windows and 14,414 validation windows.

| Model | Train MSE | Train at 50 | Validation MSE | Validation at 50 | Validation RMSE in counts |
|---|---:|---:|---:|---:|---:|
| Original 20M | 0.0085317 ± 0.0018853 | 0.020509 ± 0.0044587 | 0.0083814 ± 0.00078634 | 0.021247 ± 0.0016504 | 185 ± 12.254 |
| Without 12Y | 0.0066887 ± 0.0004814 | 0.016067 ± 0.0010652 | 0.0076818 ± 0.00016545 | 0.020471 ± 0.0010611 | 165.59 ± 3.4052 |

## A · Unseen positions on familiar objects · 44,246 windows

| Model | MSE | Frame 50 MSE | Skill (%) | Change MSE | RMS ratio | Cosine |
|---|---:|---:|---:|---:|---:|---:|
| Original 20M | 0.019037 ± 0.0012463 | 0.040717 ± 0.0025997 | 35.443 ± 4.2266 | 0.00094773 ± 2.506e-06 | 0.14318 ± 0.0057228 | 0.10976 ± 0.0092687 |
| Without 12Y | 0.019604 ± 0.0018876 | 0.04038 ± 0.0037359 | 33.519 ± 6.4013 | 0.00094743 ± 2.031e-06 | 0.16915 ± 0.014856 | 0.11829 ± 0.001717 |

## B · Unseen duct tape at familiar poses · 50,827 windows

| Model | MSE | Frame 50 MSE | Skill (%) | Change MSE | RMS ratio | Cosine |
|---|---:|---:|---:|---:|---:|---:|
| Original 20M | 0.0050731 ± 0.0003814 | 0.015002 ± 0.0011488 | 56.365 ± 3.2806 | 0.00088938 ± 1.046e-06 | 0.11816 ± 0.0092328 | 0.087454 ± 0.0068991 |
| Without 12Y | 0.0044599 ± 0.00013104 | 0.013366 ± 0.0003901 | 61.639 ± 1.1271 | 0.00088747 ± 1.382e-07 | 0.11895 ± 0.005694 | 0.096757 ± 0.00055671 |

Skill measures the percentage reduction in MSE against holding the last reading fixed. Change MSE, RMS ratio and cosine compare consecutive changes at frames 11–50. An RMS ratio of 1 means matching amplitude. Higher cosine means closer directional agreement.
