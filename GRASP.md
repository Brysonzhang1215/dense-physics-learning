# Physical context and multi-scale change prediction

**Context alone gave the lowest mean forecast error on both tests.** Relative to the
tactile-only Channel Transformer, it reduced mean squared error by 3.1% at new
positions and 4.0% on unseen duct tape. The tape improvement held for each
seed. The position improvement came from seed 44.

[**A · 12 new-position comparisons**](grasp_results/positions/README.md) ·
[**B · 12 unseen-tape comparisons**](grasp_results/tape/README.md) ·
[All six metrics with sample SD](grasp_results/tables.md) ·
[Raw trajectories](grasp_results/trajectories.csv)

Each graph compares four predictions from the same 30 observations. Rows are
X, Y and Z in raw sensor counts with identical limits across models. All 24
[original windows](video_results/examples.json) appear, including failures.
The scores below cover every eligible 50-frame window and all 72 channels.

## A · Unseen positions on five familiar objects

The test includes 44,246 windows from 340 grasps in 14 held-out position
groups. All repetitions and angles of each position stayed together.

| Model | MSE | Frame 50 MSE | Skill vs persistence | Seeds beating baseline on MSE |
|---|---:|---:|---:|---:|
| Tactile baseline | 0.018477 | 0.039333 | 38.28% | — |
| **Context only** | **0.017910** | **0.038928** | **40.17%** | 1/3 |
| Multi-scale loss only | 0.018098 | 0.039470 | 39.55% | 1/3 |
| Combined | 0.018111 | 0.040060 | 39.50% | 1/3 |

Context reduced MSE by 24.6% for seed 44. It raised MSE by 16.7% for seed
42 and 4.9% for seed 43. That makes the mean advantage sensitive to the
training seed. The combined model reduced average MSE by 2.0% but increased
frame-50 MSE by 1.8%.

In [A10, the Coke can](grasp_results/positions/A10.png), the loss-only model
tracked the Y rise better, reducing Y RMSE from 3,227 to 1,568 counts. All
four models missed the abrupt Z drop. At frame 50 each was more than 12,000
counts too high. On [A12, the brush](grasp_results/positions/A12.png),
context increased Z RMSE from 188 to 925 counts.

## B · Unseen duct tape at familiar positions and angles

The test includes 50,827 windows from 390 grasps. These 35 positions and their
angles occurred on familiar wood surfaces. Duct tape and metal stayed outside
training, normalization, loss calibration and validation. Metal was never scored.

| Model | MSE | Frame 50 MSE | Skill vs persistence | Seeds beating baseline on MSE |
|---|---:|---:|---:|---:|
| Tactile baseline | 0.005223 | 0.015310 | 54.64% | — |
| **Context only** | **0.005016** | **0.014861** | **56.44%** | 3/3 |
| Multi-scale loss only | 0.005034 | 0.014976 | 56.28% | 2/3 |
| Combined | 0.005273 | 0.015442 | 54.21% | 1/3 |

Context improved frame-50 MSE by 2.9% and won at that horizon for all three
seeds. The combined model raised average MSE by 1.0%. In
[B11](grasp_results/tape/B11.png), context corrected much of the upward X
drift. Its final X error was +70 counts against +1,256 for the baseline.
In [B04](grasp_results/tape/B04.png), context overshot the decline in Z,
raising Z RMSE from 41 to 167 counts. These gallery examples illustrate
individual seed-42 outcomes and were highlighted after scoring.

## Timing and amplitude at frames 11–50

The multi-scale loss increased predicted motion but reduced its alignment
with measured changes. The loss-only model raised the ratio of predicted to
observed RMS change from 0.125 to 0.131 on A and from 0.109 to 0.117 on B.
At the same time, cosine similarity fell from 0.101 to 0.095 on A and from
0.087 to 0.082 on B. Late change MSE increased on both tests for every seed.
All models predicted only about 11–13% of the observed RMS change.

Context alone had little effect on timing. Its change MSE increased 0.03%
on A and decreased 0.01% on B. The cosine measures alignment of simultaneous
successive changes. It does not measure a delay in frames. Better level
forecasts still leave much of the late motion unresolved.

![MSE changes for each matched training seed on the two tests](grasp_results/paired.png)

Percentages in the text compare the three-seed means, while each bar compares
the same seed. The [per-seed results](grasp_results/metrics.csv) and
[full-precision summaries](grasp_results/summary.csv) keep the tests separate.
Adjacent windows overlap. The sample SD describes variation across three
fits. These previously examined splits and one held-out material limit
generalization claims.

## Model and experimental controls

Every model trained from scratch on 318,303 training windows. We evaluated
14,414 validation windows at each checkpoint. The selection criterion equally
weights standardized MSE, raw MSE and the average position-level MSE ratio,
each relative to persistence. Each fit kept its earliest minimum. We
[locked all 12 selections](grasp_results/frozen.json) before scoring either
test. The average validation criterion was 0.4812 for baseline, 0.4506 for
context, 0.4542 for loss and 0.4537 for combined. Context adds 2,784
parameters to the 34,044-parameter baseline. All three baseline fits reproduced
the [previously selected weights](TRANSFER.md) exactly.

The default combined arm uses the 30 → 50 robust Channel Transformer recipe.
Its 72 tactile queries can also attend to one shared key/value token projected
by an 8 → 48 → 48 GELU network. No object ID, slip label or future reading
goes into the model. Mass and size can still act as proxies for object identity.
Keep the tactile-only baseline for this reason.

Use the nominal grams and height, length and width in mm from
[Table 1](https://doi.org/10.1038/s44182-025-00055-y). Divide each by 100.
Append manifest x/length, y/height, sin(angle) and cos(angle) after converting
degrees to radians. These are scaled initial grasp coordinates in the original
pose convention. They do not track motion or measure offset from the centre of
mass. Each trial uses one pose. All wooden surfaces share the same dimensions
and mass. For inference call ChannelTransformer(physics=True) with standardised
histories [B,30,72] and a float32 tensor of features(row) vectors [B,8] on
the same device. Load the selected checkpoint and its tactile mean and SD.

Keep MSE + 0.12 Smooth L1 (beta 0.04). Add weighted MSE on changes over
1, 5 and 10 frames with weights 0.3, 0.2 and 0.1. Prepend the last observed
reading to predictions and targets. For each lag multiply by training
persistence MSE divided by training mean squared change at that lag (floor
1e-8). This equalises the terms at persistence before applying weights.
The existing validation criterion, jitter, schedule and seeds stay fixed.

## Verification and reproduction

The [Runpod record](grasp_results/runtime.json) covers one Secure Cloud RTX 4090
with the official PyTorch 2.8.0 image. Zenodo returned HTTP 403 from the pod,
so we transferred the two verified input files over SSH. All 77 returned files
passed SHA-256 checks before the pod and checkpoint volume were removed.
The [preflight](grasp_results/preflight.json) uses the earlier study's model
counts as a compatibility check. Each new run stores its actual parameter
count in `grasp_results/<arm>_<seed>/config.json`.

### Inspect the published results

Run from the repository root. NumPy, PyTorch and Matplotlib suffice to
rebuild the tables and plots from the saved results. Verify hashes before
regenerating files. Rendering can differ across Matplotlib versions.

```sh
(cd grasp_results && shasum -a 256 -c checksums.sha256)
shasum -a 256 -c grasp_results/artifacts.sha256
python3 -m unittest test_transfer_channel test_grasp_context test_grasp_export
python3 grasp_summary.py
python3 grasp_pairs.py
python3 grasp_plots.py
```

The [example table](grasp_results/examples.csv) gives standardized XYZ MSE
for the displayed taxel, per-axis RMSE in counts and signed frame-50 error
(prediction minus observation). The [5,760 readings](grasp_results/trajectories.csv)
include all 80 time points for each axis. Each forecast starts at frame 1.

### Replay the selected checkpoints

Prepare `data/raw.npy` and `results/manifest.json` from the
[original dataset](https://zenodo.org/records/17336134) with `audit.py` as
described in [data preparation](RUNS.md). Their expected digests are in
[the GPU test log](grasp_results/tests.log). The following command rechecks
the 12 validation selections, recomputes [all 24 evaluations](grasp_results/replay.json)
and regenerates the seed-42 forecasts. The tables use the original GPU scores.
The replay checks for numerical agreement with relative tolerance 0.0002
and absolute tolerance 0.00000001.

```sh
CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=4 python3 grasp_export.py --replay
python3 grasp_plots.py
```

### Retrain on Runpod only

Use a fresh Runpod CUDA checkout on mounted checkpoint storage. Keep the
published results separate. Set `STOP_AT` to an approved Unix deadline and
configure rental termination separately. The deadline interrupts training
and does not cancel the rental. With the two input files present, the suite
skips downloading the archive. Otherwise it tries Zenodo and runs the audit.

```sh
mv grasp_results grasp_results_published
bash grasp_suite.sh
python3 grasp_export.py
python3 grasp_summary.py
python3 grasp_pairs.py
python3 grasp_plots.py
```

The [suite](grasp_suite.sh) runs the tests followed by these two commands.
Use all four arms together so that one manifest locks every seed before scoring.
Retrieve and verify the outputs before deleting the rental and storage.

```sh
python3 grasp_study.py train --arms baseline context loss combined
python3 grasp_study.py score --arms baseline context loss combined
```
