# 1M vs 5M · Predicting 50 tactile frames from 30 observations

**Keep the 1M model for this training schedule.** The 5M model had 6.7%
higher mean error at new positions. On unseen duct tape the two were close,
with 0.16% higher error for 5M. Each entry below is standardized MSE
averaged across seeds 42, 43 and 44. Lower is better.

| Validation-selected checkpoint | 1M | 5M | Change with 5M |
|---|---:|---:|---:|
| Validation | **0.027191** | 0.031282 | +15.0% |
| New positions · 44,246 windows | **0.019255** | 0.020537 | +6.7% |
| New positions · frame 50 | **0.041666** | 0.041943 | +0.7% |
| Unseen tape · 50,827 windows | **0.004777** | 0.004784 | +0.16% |
| Unseen tape · frame 50 | 0.014211 | **0.014108** | −0.7% |

Results varied by seed. On new positions, 5M increased error by 27.9%
for seed 42, reduced it by 10.7% for seed 43 and increased it by 7.7%
for seed 44. On tape, 5M won for two seeds but lost by 10.4% on seed 43.
These three runs give little evidence for preferring one size on tape.

## Trajectories

[**Browse all 72 graphs**](five_results/gallery/README.md) ·
[Per-window MSE](five_results/gallery/metrics.csv) ·
[Observed and forecast readings](five_results/gallery/trajectories.csv)

| Split | Gallery | Three example windows |
|---|---|---|
| Training | [12 graphs](five_results/gallery/README.md#training) | [Training XYZ](five_results/training_xyz.png) |
| Validation | [12 graphs](five_results/gallery/README.md#validation) | [Validation XYZ](five_results/validation_xyz.png) |
| Unseen positions | [24 graphs](five_results/gallery/README.md#new-positions) | [Position XYZ](five_results/positions_xyz.png) |
| Unseen duct tape | [24 graphs](five_results/gallery/README.md#unseen-tape) | [Material XYZ](five_results/tape_xyz.png) |

Each window is from a different grasp. The gallery keeps the original 24
test windows and six training and validation examples. The 42 additional
windows were chosen from the 30 observed frames alone. The
[selection code](five_examples.py) balances low, typical and high motion
within each split and favors variety in grasp position, object and sensor.
Each graph compares the same seed-42 models on one three-axis sensor.
The curves are in raw counts and the displayed errors are standardized
MSE over 150 values. The full-split scores use all 72 channels, all windows
and three training seeds.

In this sample 5M won on 6 of 12 training windows, 7 of 12 validation
windows, 10 of 24 new positions and 16 of 24 tape windows. Counting wins
gives equal weight to small and large improvements. A large miss can change
the overall MSE substantially. For example, in [A08](five_results/gallery/positions/A08.png)
the 5M model overshot the Y rise and raised XYZ MSE from 4.21 to 30.00.
In [A23](five_results/gallery/positions/A23.png), 5M followed the Z decline
more closely and reduced XYZ MSE from 0.463 to 0.261. In
[A10](five_results/gallery/positions/A10.png), both missed the abrupt Z drop.

## Training and validation

![Mean training and validation MSE for the two model sizes](five_results/comparison.png)

[All six learning curves](five_results/learning.png) ·
[Logged steps](five_results/learning.csv) ·
[Means and sample SD](five_results/tables.md) ·
[Per-seed scores](five_results/metrics.csv) ·
[Paired changes](five_results/paired.csv)

Training curves follow 8,192 fixed windows. Training scores in the tables
include all 318,303 windows at the selected and final checkpoints.
Validation uses 14,414 windows, including all 72 channels at every check.
Every run completed six passes, or 7,464 updates. The last checkpoint and
the validation-selected checkpoint can differ.

| Training MSE on all windows | 1M | 5M |
|---|---:|---:|
| At each seed's selected step | 0.008153 | 0.007789 |
| After six passes | 0.004858 | 0.005417 |

The 5M checkpoints were selected later for every seed, at updates 7,464,
2,304 and 3,840 versus 3,584, 2,048 and 2,048 for 1M. At the same final
update, 5M had 11.5% higher training error and 10.2% higher validation
error. Increasing capacity alone did not improve the fit under these settings.
The experiment leaves open how 5M would perform with a different optimizer
schedule or more training.

## Attention and model size

Both models use one token per sensor channel plus a grasp-context token.
Each channel attends to every channel and the grasp context in a single
three-head attention block. This experiment measures the effect of
scaling that design. It cannot rank different attention mechanisms.

| Layer | 1M | 5M |
|---|---:|---:|
| Trainable parameters | 1,000,000 | 5,000,000 |
| Channel width | 264 | 576 |
| Dimensions per head | 88 | 192 |
| Local XYZ hidden units | 312 | 840 |
| Feedforward hidden units | 520 | 1,112 |
| Context hidden units | 324 | 676 |

The 1M reference uses the original settings selected in the prior experiment.
The three new 5M fits use exactly those settings and the same seeds 42, 43
and 44. Both models use FP32, AdamW, batch size 256, peak learning rate
0.001, 96 warmup updates, cosine decay, 10% dropout, weight decay 0.02
and level shifts with a standard deviation of 0.08. Both minimize MSE plus
0.12 times smooth L1 with beta 0.04.

Validation runs at initialization, every 256 updates and at the end. Each
seed keeps the earliest minimum of a score combining standardized MSE,
raw MSE and relative error across eight position groups. These three terms
have equal weight and each is measured relative to repeating the last
reading. The [selection record](five_results/frozen.json) fixes all three
checkpoints before testing. The two tests have been used in earlier
experiments and measure transfer to the same positions and material as before.

## Predict with the selected 5M model

The [forecast helper](five_forecast.py) verifies the checkpoint and accepts
30 rows of raw readings in dataset channel order. Provide the object, x,
y and angle from the grasp. A batch requires one grasp per window.

```python
import json
from pathlib import Path
import numpy as np
from five_forecast import forecaster

predict = forecaster(seed=42)
example = json.loads(Path("five_results/validation_examples.json").read_text())[0]
start = example["start"]
observed = np.load("data/raw.npy", mmap_mode="r")[start:start + 30].copy()
forecast = predict(observed, example)
assert forecast.shape == (50, 72)
```

## Verification and reproduction

The [Runpod record](five_results/runpod.json) lists hardware, costs and cleanup.
The historical 1M source digests correspond to the
[prior revision](https://github.com/Brysonzhang1215/dense-physics-learning/tree/72ab3dc1a4d5751e7994782adcad7049106658df).
With the [prepared dataset](RUNS.md) matching the [test log](five_results/tests.log),
the following steps verify the downloaded files, replay forecasts and redraw
the figures. These commands do no training.

```sh
(cd five_results && shasum -a 256 -c checksums.sha256)
python3 five_summary.py
python3 five_examples.py
python3 five_plots.py
```

For retraining, use a fresh Runpod GPU checkout with the prepared data and
mounted checkpoint storage. Configure both the approved `STOP_AT` training
deadline in Unix seconds and an independent pod stop time. The training
deadline alone does not stop billing. Preserve the published results and
verify the download before deleting temporary resources.

```sh
mv five_results five_results_published
bash five_suite.sh
```
