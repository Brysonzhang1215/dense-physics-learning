# How much does model size help the 30→50 Transformer?

**More parameters improved the training fit for all three seeds.** Increasing
width from 48 to 192 lowered full-training MSE by 31.1% after six passes.
At that same point, validation MSE rose by 43.9%. At width 192, the three
validation selections fell between steps 1,536 and 2,304. Continuing to step
7,464 reduced training error further while raising validation error in every
seed. This is evidence of overfitting late in training.

## Training and validation

![Mean MSE across the three seeds for each model width](width_results/comparison.png)

[All nine learning curves](width_results/learning.png) ·
[Measurements at every check](width_results/learning.csv) ·
[Means and sample standard deviations](width_results/tables.md) ·
[Scores by seed](width_results/metrics.csv)

All three widths take 30 frames of 72 channels plus the same grasp metadata
and predict 50 frames at once. Every run starts by repeating the last frame.
The curves show standardized MSE on a fixed 8,192-window training sample and
all 14,414 validation windows, measured in evaluation mode. The training
objective also includes smooth L1. The plots show the unsmoothed MSE component.

The table uses **all 318,303 training windows**. Each entry is a mean across
three seeds. Selected checkpoints can occur at different updates. The final
columns always refer to step 7,464.

| Width | Parameters | Selected train MSE | Selected validation MSE | Final train MSE | Final validation MSE |
|---:|---:|---:|---:|---:|---:|
| 48 | 36,828 | 0.008441 | **0.026063** | 0.007324 | **0.028134** |
| 96 | 132,060 | **0.008145** | 0.029887 | 0.005933 | 0.038830 |
| 192 | 502,236 | 0.009002 | 0.027362 | **0.005043** | 0.040496 |

Width 48 had the lowest standardized validation MSE. Width 96 won the
predefined combined validation score by 1.5% over width 48, scoring 0.44345
against 0.45030. That score also accounts for error in raw sensor units and
performance across positions. The lead is small compared to variation across
the three seeds. The width-48 control reproduced the earlier training and
validation MSE at every recorded step up to each PR #6 stop.

## Transfer to new positions and material

Each row uses checkpoints chosen on validation. The position test includes
44,246 windows on familiar objects. The material test includes 50,827
windows on unseen duct tape at familiar poses.

| Model | New positions MSE | Unseen tape MSE |
|---|---:|---:|
| [T1 + T3 reference](video_results/metrics.csv) | 0.028179 | 0.006370 |
| Width 48 | **0.017124** | 0.005064 |
| Width 96 | 0.018195 | 0.005039 |
| Width 192 | 0.019461 | **0.004942** |

Every width beat T1 + T3 on both tests for each matched seed. Compared with
width 48, width 192 raised new-position error by 13.6% and lowered tape
error by 2.4%. All three seeds saw worse position error. Only seed 42 saw
better tape error. The tape gain is therefore uncertain.

## Compare the forecasts

| Data | Checkpoint chosen on validation | After all six passes |
|---|---|---|
| Training | [XYZ trajectories](width_results/training_xyz.png) · [CSV](width_results/training.csv) | [XYZ trajectories](width_results/final_training_xyz.png) · [CSV](width_results/final_training.csv) |
| Validation | [XYZ trajectories](width_results/validation_xyz.png) · [CSV](width_results/validation.csv) | [XYZ trajectories](width_results/final_validation_xyz.png) · [CSV](width_results/final_validation.csv) |

The same seed-42 examples appear for all widths and both checkpoints.
For each split, the [selection code](width_examples.py) finds the closest
window to the 5th, 50th and 95th percentiles of motion in the 30 input
frames. It picks the sensor with the largest sum of squared changes in
those frames. All selection uses training-standardized readings. Forecasts
and per-axis RMSE are shown in raw counts. The vertical limits stay fixed
across checkpoints for each example and axis. Frame 0 is the last observation.

Look at **T03** and **V03**, the high-motion training and validation examples.
On T03, the final width-192 model brought Z error down to 777 counts RMSE
from 901 for width 48. On V03, the true Z reading settles while width 192
continues drifting downward. Its final Z error reached 1,116 counts RMSE
versus 536 for width 48. The examples illustrate individual forecasts. The
tables above include every channel and window.

![Training trajectories after six passes](width_results/final_training_xyz.png)

![Validation trajectories after six passes](width_results/final_validation_xyz.png)

## How the comparison works

The starting model is the [PR #6 context-only Transformer](GRASP.md).
This study keeps the same split, normalization, three attention heads, depth,
dropout, augmentation, objective, optimizer and learning-rate schedule.
Only the width varies across model sizes. Each uses seeds 42, 43 and 44.
The width-48 control was trained again. PR #6 used early stopping. Here every
model gets 7,464 updates with batch size 256, including a smaller last batch
each pass. Each model sees all 318,303 training windows exactly six times.

Validation runs before training, every 256 updates and at the last update.
The [selection rule](transfer_train.py) averages three error ratios relative
to repeating the last frame. It weighs standardized MSE, raw MSE and mean
relative error across eight validation position groups equally. The earliest
minimum wins for each seed. The width with the lowest three-seed mean of
these minima is the validation choice. This can differ from the minimum
of the blue validation MSE curve for a seed. The [frozen record](width_results/frozen.json)
pins the choices and hashes of all 18 checkpoints before either transfer test.
These tests have appeared in earlier experiments, so they provide a repeated
benchmark rather than a fresh independent replication.

## Reproduce

The [Runpod record](width_results/runpod.json) documents the rental and cleanup.
The earlier PR #6 hashes in this repository apply to the
[original revision](https://github.com/Brysonzhang1215/dense-physics-learning/tree/3ac8610d785338520ad690725bb4e086ba11548e).

Verify the original GPU outputs, then regenerate the tables and figures.
Replaying the examples requires the [prepared data](RUNS.md) matching the
[two input hashes](width_results/tests.log). The commands below only check
files, run inference and plot.

```sh
(cd width_results && shasum -a 256 -c checksums.sha256)
python3 width_summary.py
python3 width_examples.py
python3 width_plots.py
```

To retrain, use a fresh Runpod GPU checkout with the prepared data and a
writable mounted volume. Keep the published results separate and begin with
an empty output directory. Set `STOP_AT` to the approved Unix deadline in
seconds. The training cutoff does not terminate the rental. Configure an
independent pod stop time, verify the downloaded files and remove rented
resources afterward.

```sh
mv width_results width_results_published
bash width_suite.sh
```
