# Forecasting 50 tactile frames from 30 observations

**T1 + T3 achieved the lowest mean validation MSE across the 22 new fits.** Its 0.035781 was 39.0% below the matched independent-channel Transformer and 58.0% below persistence. At frame 50, MSE fell from 0.144895 to 0.091339 against that Transformer. The simpler T1 improved more positions, and the older 30-step T1 + T3 used twice made the most accurate 50-frame forecasts overall.

These are development results on eight validation groups. The [five-object transfer figures](MATERIAL_AXIS.md) come from a separate fit that excludes all tape and metal from training and validation. The mixed models here saw tape. Neither experiment establishes that the model learned physical laws.

## Selected checkpoints

All percentages in this table are MSE reductions. Persistence scored 0.085238. The [previous 30→50 Transformer](LONG30.md) scored 0.056136 on CPU from its epoch-22 checkpoint. The matched baseline uses independent Transformer fits at the same seeds, 42, 43 and 44 (42 only for the shared MLP). Each seed contributes one score. SD is the sample standard deviation, and each position win compares mean MSE across seeds for the same group.

| Architecture | Params | Seeds | MSE ± SD | vs persistence | vs published | vs matched | Positions won |
|---|---:|---:|---:|---:|---:|---:|---:|
| Transformer | 13,860 | 3 | 0.058649 ± 0.001253 | 31.2% | -4.5% | — | — |
| Shared MLP | 10,780 | 1 | 0.058382 | 31.5% | -4.0% | -2.0% | 6/8 |
| T1 · axes | 16,308 | 3 | 0.042005 ± 0.003188 | 50.7% | 25.2% | 28.4% | 7/8 |
| T3 · state | 13,908 | 3 | 0.042572 ± 0.000442 | 50.1% | 24.2% | 27.4% | 4/8 |
| T1 + T3 | 16,356 | 3 | 0.035781 ± 0.001496 | 58.0% | 36.3% | 39.0% | 5/8 |
| T2 · taxels | 16,308 | 3 | 0.060166 ± 0.002440 | 29.4% | -7.2% | -2.6% | 5/8 |
| T4 · depth | 18,732 | 3 | 0.055818 ± 0.002285 | 34.5% | 0.6% | 4.8% | 6/8 |
| T5 · GRU | 9,763 | 3 | 0.054958 ± 0.000512 | 35.5% | 2.1% | 6.3% | 7/8 |

![Training and validation loss curves on the direct 50-frame horizon](axis50_results/followup/learning_curves.png)

[Baseline and priority learning curves](axis50_results/learning_curves.png) · [Per-seed results](axis50_results/comparison.csv) · [All matched steps](axis50_results/common_steps.csv) · [Mean diagnostics](axis50_results/summary.csv) · [All leads](axis50_results/lead_scores.png) and [follow-ups](axis50_results/followup/lead_scores.png) · [Forecasts](axis50_results/forecasts.png) and [follow-ups](axis50_results/followup/forecasts.png)

## One call or two?

A second way to reach frame 50 is to call an existing [30-frame model](AXIS.md) twice. The second call consumes the entire first prediction, with no intervening sensor readings. We retain 20 frames from that second call. Both approaches start at the same 17,033 validation windows. The original 30-frame models trained on 483,455 windows and were selected on 19,633 windows, so training coverage and selection also differ.

**Calling the 30-frame T1 + T3 twice worked better on average.** It scored 0.033196 across the 50 leads. The direct fit’s 0.035781 was 7.8% higher. Its disadvantage started in the first 30 steps (0.015764 versus 0.014355) and persisted over the final 20 (0.065807 versus 0.061457). Within T1 alone, the direct fit came out slightly ahead over the last 20 (0.078831 versus 0.079621). With just eight validation groups these comparisons need confirmation.

| Architecture | Frames 1–30 | Frames 31–50 | Frame 50 | MAE | Twice over 50¹ | Direct vs twice¹ |
|---|---:|---:|---:|---:|---:|---:|
| Transformer | 0.024379 | 0.110054 | 0.144895 | 0.020089 | 0.058894 | 0.4% |
| Shared MLP | 0.023795 | 0.110263 | 0.146035 | 0.019730 | 0.057485 | -1.6% |
| T1 · axes | 0.017455 | 0.078831 | 0.106712 | 0.018691 | 0.041313 | -1.7% |
| T3 · state | 0.018999 | 0.077931 | 0.107395 | 0.020584 | 0.035488 | -20.0% |
| T1 + T3 | 0.015764 | 0.065807 | 0.091339 | 0.019468 | 0.033196 | -7.8% |
| T2 · taxels | 0.024444 | 0.113749 | 0.150944 | 0.020231 | 0.060072 | -0.2% |
| T4 · depth | 0.022469 | 0.105841 | 0.140923 | 0.019550 | 0.055339 | -0.9% |
| T5 · GRU | 0.022505 | 0.103637 | 0.137787 | 0.019738 | 0.056738 | 3.1% |

¹ The first three columns and the two-call column give MSE. The last column gives the reduction for direct prediction relative to two calls. The combined model’s paired position interval for that reduction was −12.6% to −0.3%. The model trained directly won 3 of 8 positions and 53 of 130 grasps.

![Direct prediction and repeated 30-frame prediction over common windows](axis50_results/horizons.png)

[Per-seed direct and repeated forecasts](axis50_results/direct_vs_rollout.csv) · [All original 30-frame selections replayed over 50 steps](axis50_results/rollout)

## What drives the gains?

**A single position dominates squared error.** The cardboard can at (0, 45) supplied 1,319 of 17,033 windows but 87.5% of the historical Transformer’s squared error. One grasp there, `Slip_clock/Exp2`, contributed 21.9% of total squared error. The 596 abrupt windows contributed 85.6%. Those groups overlap. The combined model cut mean abrupt-window MSE from 1.4341 to 0.8093 relative to the matched Transformer. Low-motion MSE increased from 0.000377 to 0.000463.

**T1 was more consistent across positions.** Mixing XYZ reduced MSE on 7 of 8 groups and 98 of 130 grasps. After exactly 16,380 updates, T1 averaged 0.048865 against the Transformer’s 0.065052. T1’s selected MAE was 0.01869 against 0.01947 for T1 + T3. Disabling mixing only during inference raised T1 MSE to 0.07241. Independently fitting the model without mixing gave 0.05865. Switching off a trained component changes the inputs to the learned readout.

**The level input helped large offsets and hurt ordinary offsets.** T3 reduced high-offset MSE from 0.10870 to 0.06167 and raised ordinary-offset MSE from 0.01215 to 0.02483. Its best epochs were 3, 2 and 2. By epoch 10, mean MSE had risen to 0.09201, worse than persistence. Disabling its level input at inference yielded 0.12722.

**The combined model beat T1 on all three paired seeds, but only 3 of 8 groups and 40 of 130 grasps.** Its 14.8% reduction against T1 had a descriptive position interval of −25.0% to +19.5%. The interaction in MSE units (combined − T1 − T3 + independent) was +0.011393, +0.010410 and +0.007756. The two changes delivered overlapping gains. Without mixing, level or both at inference the combined MSE rose to 0.04462, 0.11526 and 0.12513.

**T2 mixed 24 taxels per axis.** With the same trainable parameter count as T1, T2 increased pooled MSE by 2.6% against the matched Transformer. Removing the dominant group from the score reversed the result. At inference, disabling taxel mixing yielded 0.06944.

**T4 and T5 delivered smaller reductions.** A second temporal block cut pooled MSE by 4.8%. The recurrent T5 reduced it by 6.3%, and frame-50 MSE was 0.13779 versus 0.14490 for the matched direct Transformer. Every rollout was finite, maximum absolute hidden activations stayed below 1 and final RMS changes ranged from 0.159 to 0.164. Both models beat the baseline on all three seeds.

### How sensitive is the ranking?

Taxel 12 Y has a training SD of 223 counts, versus a median of 1,788. That channel accounted for 82.7% of standardised squared error in the historical Transformer but only 6.0% in sensor units. The [channel analysis](axis50_results/channels.json) gives no independent evidence of equipment failure.

For the first two columns we excluded one position or one channel **after selection**. Percentages compare with the matched baseline. The interval includes all positions, as do raw RMSE in sensor counts (averaged across seeds) and the count of grasps won.

| Architecture | Without can (0, 45) | Without 12Y | Raw RMSE | Grouped interval | Grasps won |
|---|---:|---:|---:|---:|---:|
| Transformer | — | — | 197.21 | — | — |
| Shared MLP | 8.7% | 5.4% | 194.00 | -3.5% to 12.9% | 92/130 |
| T1 · axes | 12.8% | 10.5% | 183.84 | 2.0% to 30.3% | 98/130 |
| T3 · state | -16.0% | -11.9% | 195.44 | -39.2% to 32.9% | 52/130 |
| T1 + T3 | 1.2% | 3.7% | 183.84 | -19.8% to 43.8% | 50/130 |
| T2 · taxels | 15.5% | 12.7% | 185.03 | -4.8% to 24.0% | 63/130 |
| T4 · depth | 7.5% | 5.4% | 192.20 | 3.4% to 9.5% | 90/130 |
| T5 · GRU | 4.2% | 3.7% | 193.81 | 3.1% to 7.4% | 90/130 |

![Variation across seeds and comparisons at each of eight positions](axis50_results/repeatability.png)

## Similar histories

[Nearest training histories](axis50_results/neighbors/summary.json) matched the same object and sample offset at a different position. After subtracting each history’s final reading, 6,987 windows met the training-based closeness criterion. Of these, 431 from 39 grasps led to divergent futures by the training 95th percentile criterion. Together those 431 windows contributed only 0.04% of historical forecast error. Distant matches accounted for 99.78%. With absolute levels retained only 513 histories qualified as close and none had divergent futures. This test provides little evidence that ambiguous near-matches explain most of the loss. The [example pairs](axis50_results/neighbors/examples.png) illustrate the rule.

## Compute and cost

Two Secure Cloud RTX 4090s ran in parallel at $0.89/hour each, with a shared 10 GB network volume and 30 GB container disk per GPU. We rebuilt the inputs from the public Zenodo release on the GPU and matched the original data and split hashes. The [worker logs](axis50_results/first.log) and [second worker](axis50_results/second.log) record UTC start and end times. Some runs overlapped with the [separate transfer request](axis50_results/plan.md#execution-note).

The [rental log](axis50_results/runtime.json) estimates **$4.50** for both GPUs and storage combined, including the two requests for issue #4. The cumulative estimate is **$12.18 of $15** including previous charges. The first worker finished at 14:14 UTC and the other at 14:20. Teardown waited for archive verification and one monitoring interval spanned more rental time than requested. The estimate includes about $0.35 after individual workers finished. At the check, $2.70 of the new charges had posted. Actual billing can lag.

SHA-256 checks passed on all 206 returned comparison files including 22 selected checkpoints, plus 16 files from the separate transfer work. Runpod confirmed both pods and the shared volume were gone. All 22 model selections passed CPU replay. The [published checksums](axis50_results/artifacts.sha256) cover portable model weights, configs, figures, scores, timings, logs and histories.

The following throughput, peak memory and fit times use seed 42. Each run benchmarked 512 synchronised updates after 15 warm-ups. Fit minutes exclude the benchmark, tiny diagnostic and final replay. Epoch lists follow seed order.

| Architecture | Windows/s | Peak GiB | Fit minutes | Best epochs | Final epochs |
|---|---:|---:|---:|---:|---:|
| Transformer | 30,170 | 1.22 | 9.3 | 15, 16, 26 | 25, 26, 30 |
| Shared MLP | 49,691 | 0.29 | 4.1 | 24 | 30 |
| T1 · axes | 11,425 | 2.20 | 24.2 | 26, 28, 17 | 30, 30, 27 |
| T3 · state | 30,233 | 1.22 | 4.2 | 3, 2, 2 | 13, 12, 12 |
| T1 + T3 | 11,828 | 2.20 | 12.7 | 6, 4, 2 | 16, 14, 12 |
| T2 · taxels | 23,212 | 1.22 | 5.4 | 3, 6, 7 | 13, 16, 17 |
| T4 · depth | 15,492 | 1.34 | 18.3 | 20, 16, 6 | 30, 26, 16 |
| T5 · GRU | 16,015 | 1.86 | 14.8 | 17, 27, 30 | 27, 30, 30 |

The shared MLP and three T5 fits missed the 90% loss reduction criterion on the two real training examples. They passed it on the existing ramp fallback in 71, 732, 716 and 729 steps respectively. We retained the failures and discarded every diagnostic model before fitting. All other models passed the real-pair check. [GPU unit checks](axis50_results/tests.log) and [CPU tests](axis50_results/cpu_tests.log) cover the training and replay paths.

For a confirmatory study, evaluate T1, T1 + T3 and the independent baseline on newly recorded positions, with the same joint and raw-unit metrics. Include the two-call strategy as a fixed comparator. Use the [prior confirmation protocol](AXIS_METHODS.md#confirmation-plan) to avoid reusing these validation groups.

## Protocol and checks

This extends the [30-frame study](AXIS.md) and its [architecture definitions](AXIS_METHODS.md) to a 50-frame horizon. The [plan](axis50_results/plan.md) keeps all 22 fits. Each model receives 30 frames of 72 readings, with no trial metadata. All observations, normalisation and residual scales are causal. The [preflight](axis50_results/preflight_cuda.json) checks 419,255 training windows from 3,210 grasps and 17,033 validation windows from 130 other grasps at eight held-out position groups. Each start needs 80 consecutive frames inside one grasp. The overlapping windows are correlated. The per-channel means and SDs use all 672,845 training frames.

Every fit starts at persistence. The Transformer residual uses the RMS of observed differences, six temporal patches of five, width 24 and three heads. The linear branch uses the 29 observed differences. T1 mixes XYZ inside each taxel, T2 mixes 24 taxels for each axis, T3 conditions on the last observed level and T4 adds a temporal block. The shared MLP uses width 64. T5 replaces the nonlinear head with a 144→16 projection, tanh, a 16-unit GRU driven by a constant and a shared scalar output over 50 steps. The linear residual remains. There is no teacher forcing.

AdamW uses LR 0.001, weight decay 0.0001, FP32 and norm clipping at 1. Batch 256 gives 1,638 updates per epoch including the final 183 examples. All epochs include full fixed-weight train and validation scores, starting at epoch zero. The minimum validation MSE over all 50 × 72 targets selects the checkpoint, with patience 10 and a 30-epoch cap. The [paired intervals](axis50_results/comparison.json) use 4,000 resamples of eight whole position groups, preserving group sizes. The same groups select the weights, making the intervals descriptive. No outer test results drive these comparisons. The [separate material study](MATERIAL_AXIS.md) uses its own five-object fit and split.

The [diagnostics](axis50_results/diagnostics) include each lead, five ten-frame bands, MAE, pooled change R², tolerance fractions at 0.005, 0.01, 0.02, 0.05 and 0.1 training SD, and errors by axis, taxel, grasp and position. Direction accuracy uses absolute changes above 0.02128 training SD, the median RMS of the last observed step in training. Low motion uses the training median future change MSE of 0.001437. Abrupt and high-offset groups exceed the respective training 90th percentiles of peak one-step RMS change (0.09518) and final observed RMS level (1.31405). Future-based groups only describe scores.

## Reproduction

Start with the [audited data](RUNS.md). The [portable weights](axis50_results/models) contain the training scaler and exact selected parameters. From the project root, use the name of any saved fit and a finite 30 × 72 input in original sensor units.

```python
from axis_weights import load_forecaster
forecast = load_forecaster("t1_42", horizon=50)
future = forecast(observations)  # (50, 72) in sensor units
```

On CPU, the following Bash commands verify the saved outputs, replay the two forecast approaches, aggregate the scores and rebuild the plots. The CPU replay uses PyTorch 2.5.1 and compares every lead with the GPU logs at relative tolerance 0.0002.

```bash
shasum -a 256 -c axis50_results/artifacts.sha256
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=4
python3 -m unittest discover
python3 axis_train.py preflight --horizon 50
python3 axis_eval.py --horizon 50 reference shared_42 transformer_{42,43,44} t{1,2,3,4,5,13}_{42,43,44}
python3 axis_rollout50.py
python3 axis_channels.py --horizon 50
python3 axis_neighbors.py --horizon 50 --baseline axis50_results/models/reference.npz
python3 axis_compare.py --horizon 50
python3 axis_rollout50.py --compare
python3 axis50_summary.py
python3 axis_plots.py --horizon 50
python3 axis50_horizons.py
```

For a new fit use a fresh working copy with an empty `axis50_results/` directory. Keep the historical selection `models/reference.npz` in that directory for comparison. Use CUDA with PyTorch 2.8.0 and CUDA 12.8, set `GPU_RATE` to the hourly price and `STOP_AT` to a Unix cutoff in seconds. Run `python3 axis_train.py preflight --horizon 50` once with CUDA visible. Start `bash axis50_suite.sh first` and optionally `bash axis50_suite.sh second` on separate GPUs sharing a filesystem. A directory reservation prevents duplicate work. For an individual fit, use `HORIZON=50 bash axis_phase.sh single t1 42`. The cutoff stops training. Release rented hardware separately.
