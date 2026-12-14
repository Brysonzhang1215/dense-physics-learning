# New grasp positions and unseen materials

**Both Transformers transferred to unseen duct tape and the metal bar.** The largest failures occurred on a familiar material at two new positions. On bare wood, 50-step forecasting increased overall error by 8.8% even though it improved 149 of 180 individual grasps.

For this experiment, two fresh Transformers learned only from bare wood and wood wrapped in baking paper. Their training data and scalers excluded every duct-tape and metal-bar grasp, both cans and the brush. Both models saw only the initial 30 frames of each test window.

![Mean forecast error reduction and final-frame performance on new positions and materials](debug_results/material/transfer.png)

## Results for the independent material test

Each gain is 100 × (1 − model MSE / last-reading MSE). A negative value means the forecast was worse than copying the last observation. MSE averages squared errors over each complete forecast, all 72 channels and every eligible window. Large errors therefore carry more weight. The wins columns count grasps with lower average error than the baseline.

| Condition | 30-step gain | Wins | 50-step gain | Wins |
|---|---:|---:|---:|---:|
| Both familiar surfaces at new positions | **16.6%** | 265/300 | **13.8%** | 262/300 |
| Bare wood at new positions | 1.7% | 152/180 | −8.8% | 149/180 |
| Baking paper at new positions | 38.9% | 113/120 | 37.5% | 113/120 |
| Unseen duct tape at familiar positions | **49.6%** | 409/410 | **41.1%** | 403/410 |
| Unseen duct tape at new positions | 51.8% | 119/120 | 57.6% | 118/120 |
| Unseen metal bar | **62.1%** | 338/340 | **58.6%** | 338/340 |

The most direct test of a new covering is duct tape at familiar positions. It holds all the tested grasp coordinates and angles within the training set. Changing to the metal bar changes the entire object too. Each set has a different level of movement, so the higher relative gain on metal does not imply that new materials are generally easier.

### Where the models failed

On bare wood the same two XY coordinates account for both models’ losses against the baseline. The other eight coordinates improve at both horizons. At (150, 30) the 50-step model also lost ground on paper, while still improving on tape. Each table entry below is the percentage error reduction for all grasps at one coordinate and surface, pooling angles and repetitions. The tape column tests a new surface and a new position at the same time.

| Held-out XY | Bare 30 | Bare 50 | Paper 30 | Paper 50 | Tape 30 | Tape 50 |
|---|---:|---:|---:|---:|---:|---:|
| (0, 30) | -21.2% | -44.9% | 44.7% | 38.2% | 65.0% | 60.2% |
| (30, 0) | 47.3% | 40.2% | 44.1% | 37.1% | 44.8% | 38.0% |
| (50, 5) | 48.2% | 42.7% | 44.1% | 40.2% | 49.3% | 46.1% |
| (55, 30) | 62.8% | 69.3% | 69.4% | 66.6% | 76.2% | 76.5% |
| (75, 30) | 55.7% | 60.7% | 50.6% | 44.2% | 45.9% | 40.0% |
| (90, 30) | 48.0% | 50.9% | 52.0% | 46.1% | 44.1% | 35.8% |
| (100, 0) | 49.3% | 44.8% | 50.8% | 47.4% | -11.1% | 18.8% |
| (120, 0) | 51.2% | 46.8% | 49.3% | 43.6% | 48.1% | 41.8% |
| (145, 20) | 15.6% | 4.4% | 54.6% | 43.2% | 61.8% | 61.9% |
| (150, 30) | -40.4% | -55.7% | -31.7% | -9.1% | 54.4% | 56.9% |

### Original mixed-object training

These results come from the [main 30→30 and 30→50 experiments](LONG30.md). Their training included all three wood surfaces, two cans and a brush. Test A isolates new positions on familiar objects. Test B holds out the metal bar as an object, so its results answer a different question from the material transfer test above.

| Familiar surface | Unseen XY | Grasps | 30-step gain | 50-step gain |
|---|---|---:|---:|---:|
| Brush | (135, 15) | 10 | 17.2% | 11.3% |
| Soda can | (90, 15) | 10 | 6.9% | -10.2% |
| Cardboard can | (225, 45) | 10 | 35.9% | 33.3% |
| Cardboard can | (240, 45) | 10 | 34.3% | 14.2% |
| Bare wood | (150, 30) | 15 | -128.5% | -326.2% |
| Baking paper | (150, 30) | 10 | -58.1% | -89.1% |
| Duct tape | (150, 30) | 10 | 52.0% | 46.2% |

## What each test isolates

The [DENSE study](https://pmc.ncbi.nlm.nih.gov/articles/PMC12518122/) describes the bare wooden bar, two wooden bars wrapped with baking paper or duct tape, and the metal bar. Here a surface is the material touching the sensor. The sensor supplies 30 frames of contact on every test grasp. An unseen surface is one excluded from model training and scaling. It is still visible through those initial sensor readings.

| Condition | Grasps | What changes |
|---|---:|---|
| Bare wood and baking paper at new positions | 300 | The contact surfaces are familiar. All angles and repetitions at 10 coordinates are withheld. |
| Duct tape at familiar positions | 410 | A new covering at the same 37 coordinates and angles present on the training bars. This most directly tests transfer across contact materials. |
| Duct tape at new positions | 120 | Both the covering and the 10 coordinates are unseen. |
| Metal bar | 340 | The entire metal object and its surface are unseen. Shape, mass and slip behaviour may also differ. |

The [split code](material.py) starts with the original held-out wood position and draws nine more XY groups without replacement using NumPy seed 42. The same coordinates are withheld on both training surfaces. Repeats and angles stay together. The covered and bare wooden bars have identical recorded position and angle sets. The [CSV](debug_results/material/by_position.csv) gives every test position, its baseline and model MSE, the number of grasps improved, and window counts for both horizons.

### Training and checks

These are two independent diagnostic models. They start with fresh weights and fresh scalers. They never use readings from duct tape, metal, cans or the brush for updates or normalisation. The ordinary runs earlier in this project did include duct tape. The independent test therefore measures transfer within this experiment. It cannot establish generalisation to all new materials.

- Both models use 1,025 grasps on bare wood and baking paper at 37 XY locations. The 30-step model uses 153,606 training windows per epoch. The 50-step model uses 133,106. Training uses a fixed 20 passes with no checkpoint choice based on the test data. The architecture uses the original width of 24, three attention heads and the [same optimiser settings](LONG30.md) as the main study.
- [30-frame split and counts](debug_results/material/h30/config.json) · [50-frame split and counts](debug_results/material/h50/config.json) · [30-frame results](debug_results/material/h30/summary.json) · [50-frame results](debug_results/material/h50/summary.json)
- Each accuracy figure compares two errors on the same windows and uses the same training-only scaler. The two forecast lengths have different eligible windows. Each horizon therefore has its own baseline. Overlapping windows are correlated. The summaries also contain per-grasp wins and descriptive intervals from resampling XY groups.

## Reproduce or run the models

Use the [audited dataset](RUNS.md#reproduction). Move any existing `debug_results/material` aside before training. The position report also needs the two main experiments. The separate loaders reproduced the GPU examples within 0.008 raw sensor units. Independently recomputing channel means and standard deviations from just the 214,081 training frames verified the stored scalers. These commands assume the project root and the same PyTorch environment as the [forecast runs](LONG30.md).

```bash
set -e
export STOP_AT=$(($(date +%s)+5400))
bash train_transfer.sh
python material_report.py
python material_plot.py
python position_report.py
```

To run a saved model on raw measurements, pass the path to the same loader used by the main study. Use [wood_30x30.npz](models/wood_30x30.npz) or [wood_30x50.npz](models/wood_30x50.npz).

```python
from transformer_forecast import load_forecaster
predict = load_forecaster("models/wood_30x30.npz")
future = predict(history[-30:])
```
