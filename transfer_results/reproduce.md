# Reproduce the Runpod 30→50 comparison

The [experiment plan](plan.md) describes model and checkpoint selection. Run all commands from the repository root except the explicitly grouped checksum step. Use PyTorch, NumPy and Matplotlib. No new training is needed to use the saved models or view the charts.

## Predict from raw sensor readings

A history is 30 rows of 72 sensor-1 readings in taxel-major XYZ order. The function accepts a single history or a batch, applies the training-only scaler and returns 50 future rows in original counts. It loads the selected Channel Transformer, checks the checkpoint hash and disables dropout. Seeds 42, 43 and 44 are available. The gallery uses seed 42.

```python
import numpy as np
from transfer_forecast import forecaster

predict = forecaster(seed=42)
history = np.load("data/raw.npy", mmap_mode="r")[:30].copy()
forecast = predict(history)
assert forecast.shape == (50, 72)
```

## Rebuild the scores and figures

The saved table-generation inputs include the per-lead sums and raw example forecasts. The first checksum command verifies the original Runpod output. The second verifies the complete published result set. Run both before regenerating files. The tables use all 44,246 unseen-position and all 50,827 tape windows.

```bash
(cd transfer_results && shasum -a 256 -c checksums.sha256)
shasum -a 256 -c transfer_results/artifacts.sha256
python3 -m unittest test_transfer test_transfer_channel
python3 transfer_report.py --gallery robust
python3 transfer_plots.py
python3 transfer_plots.py --contrast
python3 transfer_curves.py
```

For independent CPU replay, follow [the data preparation steps](../RUNS.md) through `python3 audit.py`. Then run the following command. It checks the full split and checkpoint selection records, scores every validation-selected model seed against T1 + T3 on both tests and verifies the 5,760 axis/frame rows in the gallery. CPU predictions very close to a tolerance boundary can round differently from GPU predictions.

```bash
CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=4 python3 transfer_verify.py
```

## Train from scratch on Runpod

Use a fresh checkout on a Runpod CUDA GPU with a new output directory. The archived fit used one Secure Cloud RTX 4090 with the Runpod PyTorch 2.8.0 CUDA 12.8 image. Use a shell with CUDA visible. Preserve the previous results. The following example sets a 30-minute process deadline. Set the rental cutoff separately to fit the available budget. The process deadline does not release hardware.

```bash
mv transfer_results transfer_results_published
mkdir transfer_results
export STOP_AT=$(( $(date +%s) + 1800 ))
bash transfer_suite.sh > transfer_results/train.log 2>&1 &&
    python3 transfer_score.py > transfer_results/score.log 2>&1
```

The training script checks for a Runpod pod identifier and a CUDA GPU. It downloads the original archive when absent, checks the data and split, and trains each candidate on all eligible starts. The `preflight.json` parameter counts refer to the original #5 reference architectures. The new counts are in each candidate's `config.json`. The optimizer step is stored in the NPZ field named `epoch` for compatibility with the earlier loader. Check the corresponding `selection.json` for the selected and final steps.

The scoring script locks the three seeds for every candidate in [frozen.json](frozen.json) before evaluating any test window. Use `transfer_report.py --gallery robust` to reproduce the archived experiment. For a fresh fit, supply the new validation winner printed by the scoring script and set the chart label to match. Runpod and library versions can affect selection. Retrieve and verify the results and logs before removing the rental and storage.
