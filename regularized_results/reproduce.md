# Reproduce the 30→50 regularization experiment

The [study plan](plan.md) gives the stopping and selection rules. Use Python 3.12, PyTorch, NumPy, Matplotlib and the [original array preparation](../RUNS.md). The local fits used PyTorch 2.5.1 and Apple MPS. Keep the original `video_results`, `material_axis_results`, manifest and data arrays. From the repository root use `shasum -a 256 -c regularized_results/artifacts.sha256` before rebuilding to check the saved files.

## Use the selected model

The following example expects 30 observations, each containing 24 taxels in XYZ order, in the original sensor units. Supply an array of shape `[30,72]` or a batch of shape `[B,30,72]`. Each forecast has 50 future readings per channel. The loader applies the saved train-only normalization, disables dropout and converts predictions back to raw units. An example using the first 30 frames of the first recorded trial is shown below.

```python
import numpy as np
from regularized_eval import forecaster

history = np.load("data/raw.npy", mmap_mode="r")[:30].copy()
predict = forecaster(seed=42)  # 42, 43 or 44
forecast = predict(history)
assert forecast.shape == (50, 72)
```

## Replay results

Run from the repository root. The first command also makes the CPU and validation replay consistent on machines with CUDA. Scripts verify the data split, all checkpoint hashes against the selection record, validation losses at all 50 leads and per-grasp trial membership. The scorer reuses the issue #5 baseline forecasts on the same windows and counts both tolerance thresholds on each prediction. Only the last command is required to regenerate the figures from the tables.

```bash
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=4
python3 -m unittest discover -p 'test_regularized*.py'
python3 regularized_validation.py persistence original regularized
python3 regularized_sensitivity.py
python3 regularized_eval.py
python3 regularized_plots.py
```

## Train fresh weights

Use a separate copy on a Runpod GPU with an empty `regularized_results/` directory and the audited arrays. Start a fresh shell with CUDA visible and run the command below on the pod. Retrieve the three selected models, histories and configuration files before releasing the pod. Then run the replay commands above. The original local run predates the Runpod-only preference. A change of device can affect the numerical trajectory.

```bash
OMP_NUM_THREADS=4 python3 regularized_train.py 42 43 44 --device cuda
```

Each per-seed directory includes the configuration, curve, selection record, portable weights and per-test error sums. The weights use the existing issue #5 archive format. The `epoch` field in **these three archives** stores the optimizer step, recorded as `checkpoint_epoch_unit` in the config. The curve files use `step` for updates and `epoch` for fractional passes. The three SHA-256 values in [frozen.json](frozen.json) identify which weights were used on both tests.

Training records a full validation pass and an unaugmented 8,192-window training sample every 128 updates and at the final step. The original model recorded a full training pass at each epoch. The independently replayed training probes in the validation JSONs use exactly the same sample for the old and new selected weights. No test data are used in these checks.
