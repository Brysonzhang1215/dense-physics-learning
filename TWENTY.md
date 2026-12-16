# Scaling the 30→50 Channel Transformer to 20 million parameters

**The 20M model learned, but 1M still had the lowest average error on both
held-out tests.** I would keep 1M as the reference for future attention
experiments. All three sizes use the same form of channel attention, so this
experiment measures the effect of widening the model under a fixed schedule.

The figures below are mean standardized MSE across three seeds at each
run's validation-selected checkpoint. Lower values are better. Each
held-out column averages all 50 forecast frames, followed by frame 50 alone.

| Model | Validation | New positions | Positions at 50 | Unseen tape | Tape at 50 |
|---|---:|---:|---:|---:|---:|
| 1M | 0.027191 | **0.019255** | **0.041666** | **0.004777** | 0.014210 |
| 5M | 0.031282 | 0.020537 | 0.041943 | 0.004784 | **0.014108** |
| 20M | **0.026362** | 0.020848 | 0.043265 | 0.005063 | 0.014934 |

On the 44,246 windows from new positions, 20M had 8.3% higher MSE than 1M.
On the 50,827 windows with unseen duct tape, it had 6.0% higher MSE.
Results varied by seed. Seed 44 improved both scores over its 1M counterpart,
while seed 42 accounted for most of the increase. Three seeds give limited
evidence about the size of either difference.

The 3.1% validation improvement over 1M came from the Y axis of sensor 12.
Its contribution to total MSE fell from 0.01981 to 0.01810. Mean squared
error over the other 71 channels rose 12.0%, and raw RMSE across all
channels rose from 162.6 to 186.6 counts.

## Training and validation

![Training and validation MSE for 1M, 5M and 20M](twenty_results/comparison.png)

[All nine learning curves](twenty_results/learning.png) ·
[Recorded steps](twenty_results/learning.csv) ·
[Means and sample standard deviations](twenty_results/tables.md) ·
[Individual runs](twenty_results/metrics.csv) ·
[Paired differences](twenty_results/paired.csv)

The training curves use the same 8,192 fixed windows throughout. The
tables score all 318,303 training windows at each seed's validation-selected
checkpoint and again at the end of six passes. Validation uses all 14,414
windows. Errors cover 72 channels and 50 forecast frames, with each channel
standardized using the training set only.

For 20M, training MSE on the fixed sample fell from 0.02312 to 0.00753.
Validation MSE fell from 0.08631 at initialization to 0.02636 at the
selected checkpoints, then rose to 0.03144 by the final update. On the
full training set, final MSE was 0.00486 for 1M, 0.00542 for 5M and
0.00695 for 20M. Widening the network did not improve the training fit
within six passes.

| 20M seed | Selected step | Selected weights | Final weights at step 7,464 |
|---|---:|---|---|
| 42 | 3,840 | [Selected](twenty_results/scale_42/selected.npz) | [Final](twenty_results/scale_42/final.npz) |
| 43 | 4,864 | [Selected](twenty_results/scale_43/selected.npz) | [Final](twenty_results/scale_43/final.npz) |
| 44 | 6,656 | [Selected](twenty_results/scale_44/selected.npz) | [Final](twenty_results/scale_44/final.npz) |

![Validation errors at each forecast frame](twenty_results/validation_by_lead.png)

The [frame-level measurements](twenty_results/validation_by_lead.csv)
use the same validation windows at every lead. Frame 1 is the first
forecast after the 30 inputs. The left panel uses the checkpoint selected
for each seed and the right panel uses the final weights.

## Compare the trajectories

[**All 72 graphs**](twenty_results/gallery/README.md) ·
[Scores for every window](twenty_results/gallery/metrics.csv) ·
[Raw readings and forecasts](twenty_results/gallery/trajectories.csv)

| Split | Matched gallery | Three examples |
|---|---|---|
| Training | [12 windows](twenty_results/gallery/README.md#training) | [Training XYZ](twenty_results/training_xyz.png) |
| Validation | [12 windows](twenty_results/gallery/README.md#validation) | [Validation XYZ](twenty_results/validation_xyz.png) |
| Unseen positions | [24 windows](twenty_results/gallery/README.md#new-positions) | [Position XYZ](twenty_results/positions_xyz.png) |
| Unseen duct tape | [24 windows](twenty_results/gallery/README.md#unseen-tape) | [Material XYZ](twenty_results/tape_xyz.png) |

The [72 windows](twenty_results/gallery/examples.json), their displayed
sensors and the earlier two forecasts are fixed from the [5M experiment](FIVE.md).
Each plot shows 30 observed frames and 50 forecasts from the validation-selected
checkpoints for seed 42. Frame 0 is the last input. The traces use raw sensor
counts. The error shown in each gallery plot is the mean of 150 standardized
squared errors for the three axes of one sensor. The examples balance low,
typical and high input motion and each comes from a separate trial. Full-test
metrics include all windows and all three training seeds.

For examples where 20M helped, see the [Coke can at a new position](twenty_results/gallery/positions/A10.png)
and [high-motion tape trial](twenty_results/gallery/tape/B12.png).
For examples where it struggled, compare the [Pringles can](twenty_results/gallery/positions/A08.png)
and [typical-motion tape trial](twenty_results/gallery/tape/B19.png).
Across the displayed held-out windows, 20M had the lowest error on 3 of
24 new positions and 9 of 24 tape examples.

## Matched settings

All three sizes use three-head attention across channels. The model gives
each channel its own token, adds local information from its XYZ triplet
and uses one extra token for grasp metadata. It predicts 50 frames directly.
The sizes differ in the widths of the layers, including the dimension of
each attention head. This is a capacity comparison within one attention
design.

| Architecture | 1M | 5M | 20M |
|---|---:|---:|---:|
| Trainable parameters | 1,000,000 | 5,000,000 | 20,000,000 |
| Channel width | 264 | 576 | 1,152 |
| Dimensions per head | 88 | 192 | 384 |
| Local XYZ hidden units | 312 | 840 | 1,672 |
| Feedforward hidden units | 520 | 1,112 | 2,176 |
| Context hidden units | 324 | 676 | 1,596 |

The 20M model uses the original 1M training settings and the same schedule
as 5M. The study uses seeds 42, 43 and 44, batch size 256, FP32, AdamW,
weight decay 0.02, a peak learning rate of 0.001, 96 warmup updates and
cosine decay. Each model uses 10% dropout and training-only random level shifts
with a standard deviation of 0.08. The objective is MSE plus 0.12 times
smooth L1 with beta 0.04. The 20M fits ran on a Runpod RTX 5090. The
1M and 5M results come from the earlier 4090 runs. All sizes saw identical
numbers of training windows, while the larger models required more computation.

Validation runs at initialization, every 256 updates and at step 7,464.
The earliest minimum of the combined validation score selects one checkpoint
per seed. This score weights standardized error, raw error and the average
relative error over eight position groups equally. Each term is relative
to repeating the last observation. The [frozen selections](twenty_results/frozen.json)
precede the two transfer evaluations. The held-out sets are the same
benchmarks used in prior experiments.

## Predict 50 frames

The [forecast helper](twenty_forecast.py) loads a single 20M checkpoint
and checks its digest. It accepts 30 frames of raw counts and the grasp's
object, x, y and angle. For batches, pass a list of grasp dictionaries.

```python
import json
from pathlib import Path
import numpy as np
from twenty_forecast import forecaster

predict = forecaster(seed=42)
example = json.loads(Path("twenty_results/validation_examples.json").read_text())[0]
start = example["start"]
observed = np.load("data/raw.npy", mmap_mode="r")[start:start + 30].copy()
forecast = predict(observed, example)
assert forecast.shape == (50, 72)
```

## Reproduce

The [Runpod record](twenty_results/runpod.json) lists the image, rates,
cost estimate and cleanup. Earlier source digests refer to the
[5M revision](https://github.com/Brysonzhang1215/dense-physics-learning/tree/d9c103200edcdd9ea46ecd63d4c6f2405e96acc7).
Use the [prepared data](RUNS.md) matching the [input digests](twenty_results/tests.log).
These commands verify downloaded results, replay the saved forecasts
and generate the tables and plots.

```sh
(cd twenty_results && shasum -a 256 -c checksums.sha256)
python3 twenty_summary.py
python3 twenty_examples.py
python3 twenty_plots.py
```

For a new training run, use a fresh Runpod GPU checkout with the prepared
data and mounted checkpoint storage. Set the approved training deadline
in Unix seconds with `STOP_AT`. Configure an independent pod stop time,
since the training deadline does not end billing. Verify the downloaded
artifacts before deleting the temporary rentals.

```sh
mv twenty_results twenty_results_published
bash twenty_suite.sh
```
