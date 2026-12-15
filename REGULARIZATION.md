# Controlling overfitting in the 30→50 tactile Transformer

**Regularization reduced mean validation MSE by 27.2% and made the three runs more consistent.** The improvement was concentrated in one channel. At new positions, mean error fell 7.8%. On previously unseen duct tape, it rose 6.9%. T1 + T3 still had the lowest mean error on both tests, so it remains the stronger choice for these two transfer tasks.

[Use a checkpoint](regularized_results/reproduce.md#use-the-selected-model) · [Training protocol](regularized_results/plan.md) · [Held-out results](#held-out-results) · [Original study](VIDEO.md)

## What changed during training

![Training and validation error by seed with selected checkpoints](regularized_results/learning.png)

The original Transformer reached its lowest recorded validation MSE after one pass for every seed. The first measurement after initialization came at update 1,244. The new run checks validation every 128 updates and keeps the earliest minimum, including persistence at step zero. Each pass has 318,303 training windows. The horizontal axis counts actual windows processed, divided by 318,303.

| Seed | Original best MSE | Regularized best MSE | Change | Best update | Pass | Last update | Last MSE |
|---|---:|---:|---:|---:|---:|---:|---:|
| 42 | 0.047247 | 0.041454 | -12.3% | 1,408 | 1.13 | 2,048 | 0.044710 |
| 43 | 0.092804 | 0.043285 | -53.4% | 1,664 | 1.34 | 2,304 | 0.044550 |
| 44 | 0.037529 | 0.044627 | +18.9% | 3,456 | 2.78 | 3,732 | 0.044983 |

The mean and sample SD of selected validation MSE were **0.059193 ± 0.029510** for the original model and **0.043122 ± 0.001593** after regularization. For seeds 42 and 43, early stopping retained the weights from five checks before the end. Seed 44 reached the three-pass limit. The final column shows validation MSE at the end of each run. The chart shows only the early part of the [original curves](video_results/learning.png). The new budget was at most three passes.

Using the same 8,192 unaugmented training windows for both sets of selected checkpoints, mean training MSE went from 0.009790 to 0.014369. The chart’s original dashed curves use the saved full training set losses. All validation points include the same 14,414 windows from 110 separate grasps.

## Why the score needs a second look

One Y channel on taxel 12 contributed 80.5% of the validation squared error for persistence. The Pringles can position (0, 45) contributed 84.2% of persistence error despite accounting for only 1,319 validation windows. These two groups overlap. This is one reason a gap between training and validation error alone can be misleading.

| Predictor | All 72 channels | Other 71 channels | Raw RMSE in counts |
|---|---:|---:|---:|
| Persistence | 0.086311 | 0.017060 | 267.2 |
| Original joint | 0.059193 | 0.011588 | 211.5 |
| Original with state clipping | 0.064420 | 0.010386 | 202.6 |
| Regularized joint | 0.043122 | 0.012005 | 216.0 |

**The gain did not extend to the other 71 channels.** Their validation MSE increased 3.6%, while raw RMSE across all channels rose 2.1%. Excluding the entire Pringles can position (0, 45) gives a similar result, with MSE rising from 0.009754 to 0.010095. The new model better controls large standardized errors on the dominant channel at the expense of small losses elsewhere.

The first two columns give validation MSE in standardised units. The last gives the mean across seeds of the per-seed root mean squared error after converting errors back to sensor counts. All checkpoint decisions used every channel. The 71-channel view is diagnostic only. Clipping used the original weights and restricted only the last-level state embedding input to ±3 training SD. We left the difference branch and persistence skip intact and kept this check out of the test comparison.

## Held-out results

![Skill by lead separately for new positions and new material](regularized_results/skill.png)

All three checkpoints were fixed and replayed on CPU before scoring either test. Values are means across seeds 42, 43 and 44. Skill gives the percentage reduction in MSE relative to repeating the last reading. Accuracy counts scalar errors at or below the indicated fraction of that channel’s training SD. The two thresholds use the same predictions.

### A · Unseen positions on the five training objects

On 44,246 windows from 340 grasps, regularization reduced MSE for seeds 42 and 43. Seed 44 regressed. The model still had 2.8% more error than repeating the last observation, and its ±0.05 SD accuracy dropped by 0.54 percentage points compared with the original joint model.

| Predictor | Overall MSE | Frame 50 MSE | Skill | Accuracy ±0.05 SD | Accuracy ±0.10 SD |
|---|---:|---:|---:|---:|---:|
| Regularized joint | 0.030776 | 0.069618 | -2.80% | 92.39% | 96.06% |
| Original joint | 0.033377 | 0.073394 | -11.49% | 92.92% | 96.22% |
| T1 + T3 | 0.028179 | 0.058683 | 5.87% | 93.90% | 96.77% |
| Persistence | 0.029937 | 0.064094 | 0.00% | 92.50% | 95.87% |

Paired MSE difference, regularized minus original, was -0.002602 ± 0.011788 overall and -0.003776 ± 0.027102 at frame 50. Negative differences favour regularization.

### B · Unseen duct tape at familiar positions and angles

On 50,827 windows from 390 grasps, the regularized model improved over the original joint model only for seed 43. It still reduced MSE by 36.1% relative to persistence, compared with 40.2% for the original joint model. These windows cover only positions and angles present in wood training.

| Predictor | Overall MSE | Frame 50 MSE | Skill | Accuracy ±0.05 SD | Accuracy ±0.10 SD |
|---|---:|---:|---:|---:|---:|
| Regularized joint | 0.007358 | 0.020650 | 36.10% | 93.63% | 96.69% |
| Original joint | 0.006886 | 0.018544 | 40.20% | 93.81% | 96.78% |
| T1 + T3 | 0.006370 | 0.018093 | 44.68% | 94.61% | 97.15% |
| Persistence | 0.011515 | 0.029605 | 0.00% | 92.65% | 95.81% |

Paired MSE difference, regularized minus original, was +0.000473 ± 0.001641 overall and +0.002106 ± 0.003834 at frame 50. Negative differences favour regularization.

## Training changes and limitations

The [training code](regularized_train.py) retains the joint Transformer’s 144 tokens, 129,344 trainable parameters, 30 observed frames, 50 future frames and the [issue #5 split](video_results/plan.md). A final LayerNorm without learned parameters normalizes each token before readout. Dropout of 15% applies to the attention and feedforward residual paths and to the readout input. AdamW uses 0.05 weight decay, 64 steps of warmup and cosine decay from a peak learning rate of 0.0008.

During training, each window gets a random permutation of its 24 taxels and a random sign for each axis. Every frame in that window, including the 50 targets, receives the same mapping. Validation and test data remain unmodified. These are regularization heuristics and may suppress useful position and direction information. The experiment changed several settings together, so it cannot establish how much any single one helped.

The training loop stops after five consecutive validation checks without improvement, or at three passes. The [prediction function](regularized_eval.py) loads the saved best checkpoint in evaluation mode. Choose a seed to reproduce any of the three runs. These three regularized fits ran on the local Apple GPU before the project switched to Runpod-only training. The reference joint models were trained on RTX 4090s. The held-out data have been examined previously and the overlapping windows are correlated. All comparisons are descriptive.

[Replay instructions](regularized_results/reproduce.md) · [Per-seed metrics](regularized_results/metrics.csv) · [Paired deltas](regularized_results/paired.csv) · [Curves](regularized_results/curves.csv) · [By lead](regularized_results/leads.csv) · [Validation by channel](regularized_results/regularized_validation.json) · [Checksums](regularized_results/artifacts.sha256)
