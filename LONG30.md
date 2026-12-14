# Tactile Transformers with 30 input frames

**Use the 30→30 Transformer as the default.** Its error fell by 18.2% on unseen positions relative to repeating the last reading. The 30→50 model improved only 1.1% there and lost to that baseline on frames 31–50. For a 50-frame output, applying the 30-frame model twice and keeping 20 frames from the second call gave lower error than the direct 50-frame model on both original tests.

[30-frame loss curve](debug_results/long30/loss.png) · [50-frame loss curve](debug_results/long50/loss.png) · [Material transfer](MATERIALS.md)

## Forecasting the next 30 frames

**The smaller Transformer won the validation comparison.** Its validation error fell 46.9% relative to repeating the last reading. It beat that baseline at all 30 leads on both original tests. The last frame was harder at new positions, with only an 8.8% error reduction. For the separate experiments that withhold entire materials, see [new positions and unseen surfaces](MATERIALS.md).

![Training and validation loss, validation forecast error, and error reduction at each test lead](debug_results/long30/loss.png)

| Width | Parameters | Best epoch | Validation MSE | Reduction vs last reading | Grasps improved |
|---|---:|---:|---:|---:|---:|
| [24](debug_results/long30/w24/val.json) | 10,380 | 23 | **0.020019** | 46.9% | 111 of 130 |
| [48](debug_results/long30/w48/val.json) | 29,076 | 23 | 0.020882 | 44.6% | 115 of 130 |

The wider model improved more individual grasps. Width 24 had 4.1% lower overall validation MSE, the prespecified selection criterion. Both ran for 30 epochs, or 56,670 updates. In this one-seed test, the extra capacity did not improve the selection score. [Turning attention off at inference](debug_results/long30/w24/ablation.json) raised validation MSE from 0.020019 to 0.028376. The jointly trained linear branch alone gave 0.035689. Neither intervention estimates how a separate model trained without attention would perform.

### Test performance

| Data | Last-reading MSE | Transformer MSE | Overall gain | Frames 1–10 | Frames 11–20 | Frames 21–30 | Frame 30 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Validation | 0.037710 | 0.020019 | 46.9% | 68.6% | 54.4% | 41.5% | 37.0% |
| [New positions](debug_results/long30/w24/refit/A.json) | 0.056960 | 0.046581 | 18.2% | 40.1% | 23.2% | 12.8% | 8.8% |
| [Metal bar](debug_results/long30/w24/refit/B.json) | 0.003512 | 0.001409 | 59.9% | 61.1% | 63.8% | 57.9% | 55.1% |

Each percentage is the reduction in normalised MSE relative to copying the last reading over that interval. The refitted model improved 46 of 75 new-position grasps and 338 of 340 metal-bar grasps. The aggregate at new positions conceals failures on two wood surfaces. See the [position breakdown](MATERIALS.md). The metal bar is an unseen object in this split. The training set includes a soda can.

On the same complete 30-frame targets, using the previous 10-step model three times gave MSE of 0.044825 at new positions and 0.001433 on the metal bar. Direct 30-step forecasting had 3.9% higher error at new positions and 1.7% lower error on metal. Both comparisons use only the initial observation window.

![Actual and predicted tactile signals for two 30-step examples](debug_results/long30/examples.png)

The example rule uses the first grasp of each test, selects a window near the 90th percentile of motion in the input and plots its most active channel. The inputs determine the example, without looking at forecast accuracy. The brush prediction continues upward while the reading levels off. The metal prediction tracks the longer trend and misses short oscillations.

## Forecasting the next 50 frames

Using 30 observed frames, this model predicts 50 future frames in one call. The width stays at 24 and the output layers grow to 50 values per channel. The [validation minimum](debug_results/long50/w24/curve.jsonl) at epoch 22 gives a 34.1% reduction relative to copying the last observation. Disabling attention raises MSE to 0.071594. The linear branch alone gives 0.084917. Both are inference checks on the same selected weights.

![Loss curves and performance through the fiftieth forecast step](debug_results/long50/loss.png)

| Data | Last-reading MSE | Transformer MSE | Overall gain | Frames 1–30 | Frames 31–50 | Frame 50 | Grasps improved |
|---|---:|---:|---:|---:|---:|---:|---:|
| [Validation](debug_results/long50/w24/val.json) | 0.085238 | 0.056136 | 34.1% | 46.4% | 28.9% | 24.5% | 116/130 |
| [New positions](debug_results/long50/w24/refit/A.json) | 0.127725 | 0.126291 | 1.1% | 11.9% | -3.6% | -7.3% | 38/75 |
| [Metal bar](debug_results/long50/w24/refit/B.json) | 0.007966 | 0.003893 | 51.1% | 58.8% | 48.1% | 44.4% | 337/340 |

### Direct 50-step forecasts versus extending the 30-step forecast

On the same complete 50-step windows, positive percentages favour the direct model. The first 30 steps compare the two heads at identical forecast origins. The comparison also includes their different training windows and selected training durations.

| Test | Direct MSE | Two calls to the 30-step model | Overall gain | Frames 1–30 | Frames 31–50 |
|---|---:|---:|---:|---:|---:|
| New positions | 0.126291 | 0.119164 | -6.0% | -7.8% | -5.3% |
| Metal bar | 0.003893 | 0.003863 | -0.8% | -2.5% | -0.3% |

![Two 50-frame predictions against the observed signals](debug_results/long50/examples.png)

## The 30-frame comparison protocol

Each forecast starts with 30 consecutive sensor frames. The model predicts the following 30 frames at once, across all 72 channels, without receiving any future readings. Each forecast spans roughly 300 ms at the nominal sampling rate. The [measured timestamps](audit.py) vary, so the example plots use each grasp's own clock.

Both models use the [same patch Transformer](tactile_transformer.py) as the [10-frame experiment](TRANSFORMER.md). Each sensor trace supplies 29 observed differences. A zero at the beginning makes six tokens of five differences each. One encoder block with three attention heads and a feedforward layer twice the embedding width learns a correction alongside a shared linear filter. Each output is a change from the last reading. The correction and linear output layers start at zero, so the epoch-zero prediction repeats that reading exactly.

| Partition | Grasps | Complete 30 + 30 windows |
|---|---:|---:|
| Training | 3,210 | 483,455 |
| Validation | 130 | 19,633 |
| Combined development refit | 3,340 | 503,088 |
| Test A, unseen positions | 75 | 11,293 |
| Test B, metal bar | 340 | 51,022 |

- Both widths use the [frozen grasp split](results/manifest.json), stride 1, seed 42, FP32 and an AdamW optimiser with learning rate 0.001, weight decay 0.0001, gradient norm limit 1 and batches of at most 256 windows. Every training epoch covers 1,889 updates. Selection uses the mean squared error over all 30 leads, channels and validation windows. Validation and training curves use identical weights at each epoch.
- Each run ends at 30 epochs or after ten epochs without a new validation minimum. The best validation result across the two runs determines the architecture and duration. The [selection file](debug_results/long30/selection.json) is written before the refit. The winner is reinitialised and trained on all development grasps for that number of epochs. Normalisation uses only training data for selection and only development data for refitting.
- Test A contains five groups of spatial positions after pooling matching wood positions. Test B contains one object. These tests have been used in earlier experiments in this project. One seed and many overlapping windows limit conclusions about small differences between models. [Per-grasp summaries](debug_results/long30/summary.json) include descriptive intervals from resampling position groups together.
- The [direct and three-call comparison](debug_results/long30/rollout.json) uses the same complete 30-frame targets. The earlier 30→10 Transformer receives its own forecasts in the next input window. It gets no new measurements after the first call. The two models trained for their own selected durations with different numbers of eligible training windows. A constant-velocity extrapolation is also included.

## Use the trained model

The [30→30 weights](models/transformer_30x30.npz) include the development scaler. Inputs are raw sensor-1 values in taxel-major XYZ order. A batch shaped `(N, 30, 72)` also works. The default loader still serves the earlier 10-frame forecasts.

```python
from transformer_forecast import LONG_WEIGHTS, FIFTY_WEIGHTS, load_forecaster

predict = load_forecaster(LONG_WEIGHTS)
future = predict(history[-30:])  # shape (30, 72)
# To extend this forecast, feed the predicted frames into the same model.
import numpy as np
extended = np.concatenate([future, predict(future)[:20]])  # shape (50, 72)
direct = load_forecaster(FIFTY_WEIGHTS)(history[-30:])
```

## Reproduce

Use a separate checkout with the [audited data](RUNS.md#reproduction), including `data/raw.npy`, `data/ms.npy` and `results/manifest.json`. Keep the prior `models/transformer_B.npz` for the three-call comparison. Move the existing `debug_results/long30` directory aside first. The training command expects a fresh output directory. The cutoff is for training only. Release rented resources separately.

```bash
set -e
python -m unittest test_run test_debug test_transformer test_long
export STOP_AT=$(($(date +%s)+6400))
bash train_long.sh
python transformer_forecast.py --horizon 30
python long_report.py
python long_plot.py
python long_examples.py
```

## Reproducing the 50-frame follow-up

The embedding width was frozen at 24 from the 30-step validation comparison. The 50-step head increases the parameter count to 13,860. All 3,755 grasps still contribute complete windows. Training uses 419,255 windows and validation uses 17,033. The separate development refit uses 436,288 windows per pass. Test A uses 9,793 windows and Test B uses 44,222. The [50-step selection](debug_results/long50/selection.json) uses the lowest validation MSE across all 50 leads. This experiment does not retune the width.

For a matched comparison, the previous 30-step model makes two calls. The second call consumes the first 30 predictions. Only its first 20 outputs are needed. The [comparison file](debug_results/long50/rollout.json) contains per-lead errors for both methods on the same forecast origins. As in the 30-frame run, the `*_common` files generated by the original refit code score a ten-step diagnostic on a smaller set of windows. All figures in this report use the complete native forecasts.

Use [the 50-frame weights](models/transformer_30x50.npz) with `load_forecaster(FIFTY_WEIGHTS)` from `transformer_forecast.py`. Run the following after the 30-frame experiment, with the previous output directory `debug_results/long50` moved aside.

```bash
set -e
export STOP_AT=$(($(date +%s)+5400))
bash train_fifty.sh
python transformer_forecast.py --horizon 50
python long_report.py --horizon 50
python fifty_plot.py
python long_examples.py --horizon 50
```

## Runtime and verification

One Runpod RTX 5090 ran PyTorch 2.8.0 with CUDA 12.8. The two 30-step selection runs overlapped. The 50-step selection also overlapped with the independent transfer experiments. The times below are elapsed seconds for each job, so adding them would overstate rental time. The refit rows use the interval between the first training batch and final pass. The selection rows include evaluation of the full training and validation sets.

| Forecast | Width | Phase | Epochs | Updates | Seconds |
|---|---:|---|---:|---:|---:|
| 30→30 | 24 | Selection | 30 | 56,670 | 904.8 |
| 30→30 | 48 | Selection | 30 | 56,670 | 928.7 |
| 30→30 | 24 | Refit | 23 | 45,218 | 261.8 |
| 30→50 | 24 | Selection | 30 | 49,140 | 534.3 |
| 30→50 | 24 | Refit | 22 | 37,510 | 218.1 |

The rental lasted approximately 34.5 minutes at $1.39 per hour. Including temporary storage, the estimated cost of this batch is $0.80. Billing was pending when the pod and 10 GB storage volume were removed. The model selection runs share a GPU, so summing costs from individual training logs would double count time.

The two downloads passed all 89 SHA-256 checks. The [first](debug_results/long30/sha256.txt) and [second](debug_results/next.sha256) files record the original download inventories. Intermediate PyTorch checkpoints and NumPy prediction examples remain local. The portable weights for both main models reproduced 550 example forecasts locally with a maximum absolute difference under 0.008 raw sensor units. GPU replay checked every test lead on the complete native windows.
