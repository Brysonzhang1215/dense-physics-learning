# One million parameters for 30→50 tactile forecasting

**The 1M Transformer reduced mean squared error versus T1 + T3 by 31.7%
at new positions and 25.0% on unseen duct tape.** It won both tests for each
of the three training seeds. The original settings gave the best combined
validation score among the 1M variants, so the main comparison uses those
checkpoints. Weight averaging and stronger augmentation both increased
validation error.

| Model | New positions | New positions at frame 50 | Unseen tape | Unseen tape at frame 50 |
|---|---:|---:|---:|---:|
| [T1 + T3](video_results/metrics.csv) | 0.028179 | 0.058683 | 0.006370 | 0.018093 |
| Width 48 · 36,828 parameters | **0.017124** | **0.036615** | 0.005064 | 0.014782 |
| Width 192 · 502,236 parameters | 0.019461 | 0.042063 | 0.004942 | 0.014592 |
| Original 1M | 0.019255 | 0.041666 | **0.004777** | **0.014211** |

Values are standardized MSE, averaged across seeds. Each model predicts
all 72 channels. New positions include 44,246 windows on five familiar
objects. The tape test includes 50,827 windows at familiar positions and angles.

Compared with the 502K model, the 1M model reduced average errors by 1.1%
on positions and 3.3% on tape. All seeds improved on tape, while only
seed 42 improved on positions. The smaller width-48 model still had the
lowest mean error at new positions. Compared with width 48, the 1M model
increased position error by 12.4% and decreased tape error by 5.7%.
That tape advantage over width 48 came from seed 42.

## Training and validation

![Training and validation MSE by optimizer update](million_results/comparison.png)

[All nine runs](million_results/learning.png) ·
[Curve data](million_results/learning.csv) ·
[Scores with sample SD](million_results/tables.md) ·
[Individual runs](million_results/metrics.csv)

The plots track standardized mean squared error in evaluation mode on the
same 8,192 training windows and all 14,414 validation windows. The tables
score all 318,303 training windows at both the selected and final updates.
Every model began by repeating the last observed frame and saw the entire
training set six times.

| 1M settings | Selected train MSE | Selected validation MSE | Final train MSE | Final validation MSE |
|---|---:|---:|---:|---:|
| Original | **0.008153** | **0.027191** | **0.004858** | **0.033112** |
| Averaged | 0.008943 | 0.037720 | 0.005516 | 0.042751 |
| Augmented | 0.010022 | 0.043893 | 0.006527 | 0.054829 |

**Overfitting persists.** For the original 1M model, the selected updates
were 3,584, 2,048 and 2,048 for seeds 42, 43 and 44. At update 7,464,
full-training MSE was 3.7% below the 502K model and 33.7% below width 48.
But continuing from the selected steps raised the 1M model's validation
error by 21.8%. The Y channel of taxel 12 accounted for about 89% of that
increase. The other 71 channels also deteriorated, from 0.00748 to 0.00812
MSE. The forecast helper therefore uses the selected checkpoints.

## Forecasts on the same windows

[**All 24 original comparisons with width 48 and T1 + T3**](million_results/gallery/README.md)
· [Window scores](million_results/gallery/metrics.csv)
· [Readings and forecasts](million_results/gallery/trajectories.csv)

On the original examples the 1M model beat T1 + T3 on 8 of 12 positions
and 7 of 12 tape windows. For instance, on [B11](million_results/gallery/tape/B11.png)
the 1M model lowered XYZ MSE from 0.0471 to 0.0183. On
[A06](million_results/gallery/positions/A06.png) it missed the repeated Y
oscillations and the error rose from 0.0263 to 0.0355. These examples use
one sensor and one seed. The overall scores above include all sensors,
windows and seeds.

The four figures below compare the selected 1M model with the earlier
width-48 and width-192 Transformers. All use the selected checkpoint for seed
42. Each shows low, typical and high motion, chosen from the 5th, 50th and
95th percentiles of change over the 30 input frames. The displayed taxel has
the most motion in those inputs. The same training and validation windows
were used in the [width experiment](WIDTH.md). Frame 0 is the last observation.
Each forecast contains 50 future readings per channel in raw sensor counts.

| Split | XYZ trajectories | Readings and predictions |
|---|---|---|
| Training | [T01–03](million_results/training_xyz.png) | [CSV](million_results/training.csv) |
| Validation | [V01–03](million_results/validation_xyz.png) | [CSV](million_results/validation.csv) |
| New positions | [P01–03](million_results/positions_xyz.png) | [CSV](million_results/positions.csv) |
| Unseen duct tape | [D01–03](million_results/tape_xyz.png) | [CSV](million_results/tape.csv) |

## Model and optimization

The [Channel Transformer](transfer_channel.py) predicts 50 frames for 72
channels directly from 30 frames and one grasp-context token. It has three
attention heads of 88 dimensions each. Its 264-dimensional channel tokens
use a 312-unit hidden layer for each XYZ triplet, a 520-unit feedforward
layer and a 324-unit context encoder. This yields exactly **1,000,000
trainable parameters**. The three variants share this architecture.

| Variant | Peak learning rate | Weight averaging | Dropout | Per-taxel gain |
|---|---:|---|---:|---|
| Original (`control`) | 0.001 | None | 10% | Fixed |
| Averaged (`ema`) | 0.0004 | Exponential | 10% | Fixed |
| Augmented (`gain`) | 0.0004 | Exponential | 20% | Random during training |

Each variant ran with seeds 42, 43 and 44. All use AdamW with weight decay
0.02, a 96-update warmup, cosine decay to 10% of the peak rate and a batch
size of 256. The objective is MSE plus 0.12 times smooth L1 with beta 0.04.
Every variant adds a constant random level shift per channel during training.
The augmented variant also scales deviations from the last input reading by
the same positive factor throughout each taxel's XYZ history and target.
The factor is the exponential of a standard normal sample clipped to ±2
and multiplied by 0.30. Validation and testing use unaltered data.

Weight averaging takes the arithmetic mean of the first 200 updates and
then uses decay 0.995. These runs save and evaluate the averaged weights
throughout. Each checkpoint contains a single model. The changes are
bundled, so this comparison cannot isolate each setting's contribution.

## Checkpoint and variant selection

As in the [prior study](WIDTH.md), validation runs every 256 updates, at
initialization and at the final step of 7,464. Each seed keeps the earliest
minimum of the mean of three ratios to persistence. These use standardized
MSE, raw MSE and the average relative MSE across eight validation position
groups. The lowest three-seed mean of the selected scores chooses the 1M
variant. The [selection record](million_results/frozen.json) pins that choice
and both weights files for each run before either test is scored.

All test comparisons use the selected checkpoint of each seed. The two
tests are established benchmarks that have been evaluated in earlier
experiments. They measure transfer to new positions and to duct tape at
familiar positions, with limited evidence about other new materials.

## Predict from raw readings

The [forecast helper](million_forecast.py) loads the selected single model
for seed 42 by default and verifies the checkpoint digest. Provide the last
30 rows in the dataset's 72-channel order plus the object, x, y and angle.
It returns 50 rows of raw sensor predictions. For a batch, supply one grasp
dictionary per input window. The model uses object properties from
[the context table](grasp_context.py).

```python
import json
from pathlib import Path
import numpy as np
from million_forecast import forecaster

predict = forecaster(seed=42)
example = json.loads(Path("million_results/validation_examples.json").read_text())[0]
start = example["start"]
observed = np.load("data/raw.npy", mmap_mode="r")[start:start + 30].copy()
forecast = predict(observed, example)
assert forecast.shape == (50, 72)
```

## Reproduction

The [Runpod record](million_results/runpod.json) lists the GPU, image, cost
estimate and cleanup. For earlier source digests, use the
[previous revision](https://github.com/Brysonzhang1215/dense-physics-learning/tree/47836fe2aa7987ee5898a48c39d62885470fd84b).
Check the downloaded files and regenerate the summaries as follows.

```sh
(cd million_results && shasum -a 256 -c checksums.sha256)
python3 million_summary.py
```

The following commands use checkpoint inference and plotting. Prepare the
[public dataset](RUNS.md) first. Its SHA-256 hashes are in the
[Runpod tests](million_results/tests.log). The prior comparison weights
and fixed gallery windows are already in the repository.

```sh
python3 million_examples.py
python3 million_plots.py
python3 million_gallery.py
```

For a new training run, use a clean Runpod GPU checkout on mounted
checkpoint storage with the prepared data. Set `STOP_AT` to the approved
Unix deadline and configure a separate stop time for the rental. The
training deadline alone does not stop billing. Preserve the published files
separately and verify the outputs before removing the temporary resources.

```sh
mv million_results million_results_published
bash million_suite.sh
```
