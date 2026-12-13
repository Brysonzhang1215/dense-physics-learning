# Can the model learn to forecast touch?

**Yes.** A network with 7,020 trainable parameters cut validation MSE by **70.2%** on the 30→10 task. It beat copying the last observed frame on 129 of 130 validation grasps. After refitting, it reduced error on unseen positions by 37.7% and on the metal bar by 64.6%. Those last two sets had already been evaluated in the [original study](RUNS.md). All debugging and model selection here used inner splits.

![Training and validation by epoch](debug_results/loss.png)

Each curve starts at an exact copy of the last observation, with all learned output weights zero. Each point is a full pass at fixed weights after that epoch. Training and validation have different distributions, so their absolute levels differ even at initialisation. The plots show every measurement with no smoothing. Validation improves quickly, then fluctuates. Both original-length runs reached their lowest validation MSE at epoch 19. We kept training until patience 10 expired.

![Inside the first epoch on two additional seeds](debug_results/updates.png)

The largest change occurs early. On seed 44, validation MSE fell from 0.005923 to 0.003470 after 128 updates and 0.002569 after 1,024. One 30→10 epoch spans 2,140 updates. Extra first-epoch measurements did not enter checkpoint selection.

## Diagnosis and fix

[Independent replay](debug_results/diagnosis.json) reconstructed the original validation windows with a separate indexing path. The original GRU MSE was 0.13845 for A and 0.11673 for B. Differences in mean levels between grasps account for 95.6% of training signal energy after per-channel standardisation. A constant error per channel within each trial accounts for 87.3% and 73.2% of the original GRUs' squared validation errors, respectively. These offsets are a diagnostic computed after prediction. The models never receive a trial mean calculated from the future.

1. Predicting changes with the original 128-unit GRU reduced the offset problem, yet its training loss kept falling as validation worsened. Its best A checkpoint was the initial baseline, and B gained just 1.6%.
2. A single learned linear temporal filter applied independently to every channel improved B by 47.3%. A small recurrent encoder shared across traces improved it by 65.6%.
3. The strongest 30→10 run combined a linear filter with a two-hidden-layer SiLU network. Both operate on consecutive differences with the same weights for all 72 channels. The nonlinear branch divides each observed history of differences by its own root mean square with a small floor, then restores that scale to its output. Both branches predict corrections to the last reading. The task and absolute forecast MSE stayed the same.
4. Applying trained corrections to the wrong grasps increased B's error from 0.001763 to 0.009379, worse than copying the last observation (0.005923). This control cyclically shifts corrections by half the validation set while preserving every last reading and verifying the source grasp changes. For B, low-change MSE improved from 0.000184 to 0.000083 and high-change MSE from 0.014482 to 0.004268. These strata use the training median of mean squared change over the forecast.

## What mattered

All rows below use all eligible windows, stride 1 and the same primary split unless labelled alternate. Each comparison uses its own last-frame MSE. Absolute MSE across differing contexts and horizons includes different prediction times.

| Model or change | Frames | Parameters | Best epoch | Validation MSE | Reduction |
|---|---:|---:|---:|---:|---:|
| Change GRU, 128 units | 50→25 | 103,496 | 0 | 0.022835 | 0.0% |
| Change GRU, 128 units | 30→10 | 103,496 | 1 | 0.005828 | 1.6% |
| Shared linear filter | 30→10 | 290 | 9 | 0.003122 | 47.3% |
| Shared GRU, 16 units | 30→10 | 1,274 | 11 | 0.002035 | 65.6% |
| Shared network, width 16 | 30→10 | 1,212 | 11 | 0.001950 | 67.1% |
| **Shared network, width 64** | **30→10** | **7,020** | **19** | **0.001763** | **70.2%** |
| Shared network, width 128 | 30→10 | 21,932 | 19 | 0.001807 | 69.5% |
| Width 64, 10 input frames | 10→10 | 5,540 | 12 | 0.002736 | 62.1% |
| Width 64, 50 input frames | 50→10 | 8,500 | 18 | 0.001245 | 75.2% |
| Width 64, 5 forecast frames | 30→5 | 6,550 | 16 | 0.000559 | 72.3% |
| Width 64, original task A | 50→25 | 10,210 | 19 | 0.006863 | 69.9% |
| Width 64, seed 43 | 30→10 | 7,020 | 15 | 0.001865 | 68.5% |
| Width 64, seed 44 | 30→10 | 7,020 | 11 | 0.001822 | 69.2% |
| Width 64, alternate split | 30→10 | 7,020 | 20 | 0.001348 | 36.3% |

**Context length.** On the same 17,683 forecast origins and leads 1–10, the 10-, 30- and 50-frame inputs gave MSEs of 0.001811, 0.001539 and 0.001366, respectively. The 50→10 screen is promising for later forecasts. A 30-frame context can start earlier. For the first five leads on matching origins, 30→5 scored 0.000532 and 30→10 scored 0.000509. Shortening the target alone did not improve those matched predictions.

**Repeatability.** B's best reductions were 70.2%, 68.5% and 69.2% across seeds 42–44. The 0.7-point gap between widths 64 and 128 is smaller than the seed variation. The alternate split withheld another 130 grasps from the original training pool, leaving 3,080 training grasps and excluding the original validation and tests. Positions stayed grouped across angles and wood coatings. It improved on 125 of 130 grasps and all eight grouped positions. The size of the gain depends on the split.

## Held-out results after the fixed refit

For the two originally proposed tasks, width 64, seed 42 and 19 epochs were fixed before scoring. The scaler and weights were fitted anew on 3,340 development grasps. The original 75 unseen-position grasps and 340 metal-bar grasps stayed outside both fits. The other screens were evaluated on validation only.

| Full task | Held out | Last-frame MSE | Model MSE | Reduction | Grasps improved |
|---|---|---:|---:|---:|---:|
| 50→25 | Positions | 0.035432 | 0.023045 | 35.0% | 53/75 |
| 50→25 | Metal | 0.002451 | 0.000849 | 65.4% | 338/340 |
| 30→10 | Positions | 0.012050 | 0.007504 | 37.7% | 56/75 |
| 30→10 | Metal | 0.000897 | 0.000318 | 64.6% | 338/340 |

There are only five independent spatial groups in the unseen-position set after pooling matching wood positions. For the 30→10 refit, the descriptive 95% interval for reduction in equal-grasp MSE is 5%–65% there and 60%–67% on metal, resampling position groups 2,000 times. These results establish forecast learning on this dataset. They cannot establish broad generalisation.

[Full comparison and group intervals](debug_results/comparison.json) · [A logs](debug_results/shared_A) · [B logs](debug_results/shared_B) · [All runs](debug_results)

## Run the trained models

Only NumPy and the two small weight files in [models](models) are needed for inference. Inputs are raw sensor-1 readings, taxel-major XYZ, taken from one grasp. Both models return raw readings. Do not pass normalised measurements.

```python
from forecast import forecast
future = forecast("B", history[-30:])  # (30, 72) in, (10, 72) out
longer = forecast("A", history[-50:])  # (50, 72) in, (25, 72) out
```

## Reproduce the investigation

Use a separate checkout so new measurements cannot overwrite earlier ones. Follow [the data instructions](RUNS.md#reproduction) through the audit and retain the frozen manifest. Move the checked-in debug_results directory aside before training. Use PyTorch 2.8.0 with CUDA 12.8 and the dependencies in requirements.txt. The original-checkpoint audit in diagnose.py needs the original local GRU checkpoints. Binary training states and raw data are excluded from Git.

```bash
python -m unittest -v test_run test_debug
export STOP_AT=$(($(date +%s)+10000))
bash debug_pair.sh gru diff
bash debug_pair.sh shared shared --width 64
for group in sizes controls lengths repeats; do bash debug_screen.sh "$group" || exit 1; done
python debug_train.py recurrent tracegru 30 10 --width 16 --epochs 15 --trace
python debug_refit.py
python debug_compare.py
python debug_plot.py
python forecast.py
```

The two paired screens benchmark solo and concurrent workloads before fitting. Training used FP32, AdamW at 0.001, weight decay 0.0001, norm clipping at 1, shuffled batches of 256 including the final partial batch, patience 10, and limits of 100 epochs for the main pairs, 20 for the extra screens and 15 for the shared recurrent model. Seed 42 was used unless stated. The diagnostic pair of high-change windows did not meet the 90% overfit threshold in eight runs, including B. Sharing one temporal rule across channels limits memorisation of arbitrary motion. Those runs preserve tiny_failure.json and passed the predictable synthetic sequence and checkpoint-resume tests instead. These checks do not enter the reported curves. All 14 selected checkpoint validation scores were independently replayed on CPU. The exported weights were compared to 600 forecast windows from four saved GPU examples with maximum absolute difference under 0.004 raw units.

The RTX 5090 rental lasted about 8 minutes 49 seconds including transfers and checks, at $1.39/h. Estimated cost was about $0.21 including prorated 10 GB temporary storage, pending billing. The GPU and volume were deleted after checksum verification. Per-job time estimates overlap. STOP_AT limits training and does not terminate a rental.
