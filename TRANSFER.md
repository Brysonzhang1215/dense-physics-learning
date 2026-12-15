# 30→50 Channel Transformer beats T1 + T3 on both transfer tests

The model selected on validation had **34.4% lower mean squared error at new positions** and **18.0% lower error on unseen duct tape**. It won each of the six paired comparisons across seeds 42, 43 and 44, both overall and at frame 50. These are results for one network per seed. The ensemble is reported separately below.

[**A · 12 unseen-position trajectories**](transfer_results/positions/README.md) · [**B · 12 unseen-material trajectories**](transfer_results/tape/README.md) · [Use the model](transfer_results/reproduce.md#predict-from-raw-sensor-readings) · [Learning curves](#overfitting)

## Trajectories in raw sensor units

![Seed 42 predictions for a high-change bare wood grasp and a high-change tape grasp](transfer_results/trajectories.png)

The first pair repeats the two high-change examples from issues #4 and #5. Both models struggle with oscillations. On bare wood the new model drifts downward on X and Z. On tape the new model overshoots X. These are individual taxels, while the tables score all 72 channels in every eligible window.

![Seed 42 brush and tape forecasts with separate X, Y and Z panels](transfer_results/contrast.png)

The second pair illustrates improvements and was highlighted after scoring. Both windows were already among the [24 frozen examples](video_results/examples.json). In A12 the brush’s measured Z at frame 50 was 43,497 counts. The Channel Transformer predicted 43,406 and T1 + T3 predicted 41,184. Both underestimated X and Y. In B04 the new model follows the rising Y trace on tape more closely through the final frames.

## Held-out results

Each model uses 30 observed frames to predict 50 future frames in one call. MSE is in squared training SD units. Accuracy counts each scalar prediction within the indicated fraction of that channel’s training SD. Skill is the percent MSE reduction against repeating the last reading. Means give each training seed equal weight. The test sets are scored separately.

### A · Unseen positions on five familiar objects

All 44,246 windows in 340 grasps at 14 held-out position groups. All angles and repetitions stayed together. Overall error fell **34.4%** against T1 + T3 and frame-50 error fell **33.0%**.

| Predictor | MSE | MSE at 50 | Skill | Accuracy ±0.05 SD | Reference ±0.10 SD |
|---|---:|---:|---:|---:|---:|
| **Channel Transformer** | **0.018477** | **0.039333** | **38.28%** | **94.50%** | **97.21%** |
| T1 + T3 | 0.028179 | 0.058683 | 5.87% | 93.90% | 96.77% |
| Persistence | 0.029937 | 0.064094 | 0% | 92.50% | 95.87% |

The Channel Transformer won on 314 of 340 grasps after averaging each grasp’s error across seeds. **Brush was the exception** at the object level. The single brush position has only ten grasps. The full [trial table](transfer_results/trials.csv) includes every failure.

| Object | Grasps won | Channel Transformer MSE | T1 + T3 MSE | Error reduction |
|---|---:|---:|---:|---:|
| Bare wood | 166/180 | 0.006842 | 0.015845 | 56.8% |
| Baking paper on wood | 119/120 | 0.004913 | 0.007948 | 38.2% |
| Coke can | 9/10 | 0.250225 | 0.349534 | 28.4% |
| Pringles can | 16/20 | 0.087735 | 0.106335 | 17.5% |
| Brush | 4/10 | 0.017224 | 0.011456 | −50.3% |

### B · Duct tape at familiar positions and angles

All 50,827 windows in 390 grasps at 35 familiar positions. The new model won on 380 of 390 grasps. Overall error fell **18.0%** against T1 + T3 and frame-50 error fell **15.4%**.

| Predictor | MSE | MSE at 50 | Skill | Accuracy ±0.05 SD | Reference ±0.10 SD |
|---|---:|---:|---:|---:|---:|
| **Channel Transformer** | **0.005223** | **0.015310** | **54.64%** | **95.16%** | **97.56%** |
| T1 + T3 | 0.006370 | 0.018093 | 44.68% | 94.61% | 97.15% |
| Persistence | 0.011515 | 0.029605 | 0% | 92.65% | 95.81% |

![Two tests shown separately with skill and accuracy at every lead](transfer_results/lead_curves.png)

### Paired MSE by seed

Negative differences favour the new model. The baseline is the original five-object T1 + T3 with identical starts, channels and seed. The [paired results](transfer_results/paired.csv) include every model.

| Test | Seed | Channel Transformer | T1 + T3 | Difference | Difference at 50 |
|---|---:|---:|---:|---:|---:|
| New positions | 42 | 0.016709 | 0.026179 | −0.009471 | −0.018856 |
| New positions | 43 | 0.017133 | 0.029745 | −0.012612 | −0.022682 |
| New positions | 44 | 0.021589 | 0.028612 | −0.007023 | −0.016512 |
| Tape | 42 | 0.005618 | 0.006382 | −0.000764 | −0.001880 |
| Tape | 43 | 0.005008 | 0.006255 | −0.001246 | −0.003055 |
| Tape | 44 | 0.005043 | 0.006474 | −0.001431 | −0.003414 |

## Overfitting

The [selected model](transfer_channel.py) gives each channel one token with 29 normalized changes, a bounded last level, log movement scale and a learned axis label. It shares a local encoder across XYZ triplets, then uses three attention heads across all 72 tokens. There is no location-specific embedding. A linear difference branch and a learned correction start at zero, so an untrained model repeats the last observation.

We used 10% dropout, AdamW weight decay of 0.02, a small random offset shared across the history and target for each channel, and MSE plus 0.12 times smooth L1 loss. Training used every eligible stride-one start each full pass. We checked all 14,414 validation windows every 256 updates and stopped after six checks without improvement or six passes.

One unusual Y channel dominated the [previous validation results](REGULARIZATION.md). The new selection score gives equal weight to standardized MSE, raw sensor MSE and the average of eight position-level MSE ratios. Each is measured relative to validation persistence. No channel was removed. All twelve selections were [locked](transfer_results/frozen.json) before test scoring. A circle marks the selected checkpoint, which can differ from the minimum of standardized MSE alone.

![Per-seed training, validation and selection curves](transfer_results/learning.png)

Compared with the [previous regularized joint model](REGULARIZATION.md), selected validation MSE fell from 0.043122 to 0.031585. Excluding taxel 12 Y for diagnosis only, the other 71 channels improved from 0.012005 to 0.007708. Mean raw validation RMSE fell from 216.0 to 167.0 counts. The learning curves still show occasional validation rebounds. The new model, loss, training and selection rule changed together, so the results do not isolate a single cause.

### All candidates

The [plan](transfer_results/plan.md) specified four independent fits per seed and a separate arithmetic mean of their forecasts. The validation winner is called `robust` in the files. The simpler channel model also beat T1 + T3. Combining four networks gave lower MSE at the expense of four forward passes.

| Model | Trainable parameters | Selection score ↓ | Positions MSE | Tape MSE |
|---|---:|---:|---:|---:|
| T1 + T3 reference | 16,356 | — | 0.028179 | 0.006370 |
| One-block patch | 31,368 | 0.6331 | 0.022584 | 0.005590 |
| Channel with MSE | 34,044 | 0.5073 | 0.018521 | 0.005301 |
| Two-block patch with mixed loss | 50,328 | 0.6073 | 0.025338 | 0.006194 |
| **Channel with mixed loss** | **34,044** | **0.4812** | **0.018477** | **0.005223** |
| Four-model ensemble | 149,784 | — | 0.017043 | 0.004821 |

The new model has about twice the parameters of T1 + T3. Neither tape nor metal entered training, statistics or validation. These held-out windows overlap and have been studied before. The material result covers duct tape at familiar poses. It does not establish transfer to every new material.

## Verification and compute

One Runpod Secure Cloud RTX 4090 trained all twelve models. The [rental record](transfer_results/runtime.json) lists costs and cleanup. We verified all 60 returned files by SHA-256 and released the pod and network volume. Independent [CPU replay](transfer_results/cpu_replay.json) reproduced all six wins and the forecasts in the gallery. At each tolerance, counts differed by at most three individual readings per seed and test because of floating-point rounding. Tables use the original GPU forecasts.

[Reproduce, verify or predict](transfer_results/reproduce.md) · [Metrics](transfer_results/metrics.csv) · [By lead](transfer_results/leads.csv) · [Means and sample SD](transfer_results/summary.json) · [All trajectory readings](transfer_results/trajectories.csv)
