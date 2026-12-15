# Does T1 + T3 transfer to a new position or a new surface?

**At familiar poses, the model reduced error on previously unseen duct tape by 43.1%.** At new positions it reduced error on baking paper by 8.9% and more than doubled error on bare wood. A single wood position accounted for 74.2% of the model’s squared error on that surface.

[New positions](#a-new-positions) · [Unseen duct tape](#b-unseen-duct-tape) · [Unseen object and material](#unseen-object-and-material) · [Training and provenance](#which-weights-were-eligible) · [Reproduction](#reproduction) · [Issue #4](https://github.com/Brysonzhang1215/dense-physics-learning/issues/4)

One 30→30 Transformer trained on bare wood and baking paper made all forecasts. **Accuracy** counts individual predictions within ±0.1 training SD of the true channel reading, a proxy tolerance. **Skill** measures the percentage decrease in mean squared error (MSE) relative to repeating the last observation. Negative skill means larger errors. All summary percentages cover the full forecast unless marked frame 30.

## A. New positions

We withheld the same ten XY coordinates on both familiar surfaces, including every angle and repeat. The model beat persistence on 7 of 10 bare-wood positions and 8 of 10 baking-paper positions. Bare-wood skill became negative at frame 6 and stayed negative through frame 30. At (150, 30), the model’s MSE on bare wood was **6.22 times** that of persistence. The number of accurate readings alone obscures the magnitude of the misses.

| Surface | Grasps | Windows | Accuracy | Persistence accuracy | Skill | Frame 30 skill | Grasps improved |
|---|---:|---:|---:|---:|---:|---:|---:|
| Bare wood | 180 | 26,920 | 97.95% | 97.32% | −114.6% | −168.2% | 136/180 |
| Baking paper | 120 | 18,101 | 97.32% | 95.96% | +8.9% | +8.7% | 109/120 |

![Tolerance accuracy on bare wood and baking paper at withheld positions](material_axis_results/positions_accuracy.png)

![Prediction skill at new positions, with losses visible below zero](material_axis_results/positions_skill.png)

![Observed and future readings on both familiar surfaces in typical and high-change windows](material_axis_results/positions_trajectories.png)

### Each held-out position

The table pools all 30 leads within each surface and position. The heatmap separates the leads and labels frame 30 at the right.

| XY | Wood accuracy | Wood skill | Paper accuracy | Paper skill |
|---|---:|---:|---:|---:|
| (0, 30) | 96.47% | −85.8% | 96.21% | +52.5% |
| (30, 0) | 98.57% | +40.2% | 98.61% | +36.2% |
| (50, 5) | 97.96% | +34.4% | 98.49% | +33.9% |
| (55, 30) | 99.42% | +62.7% | 97.79% | +41.5% |
| (75, 30) | 99.40% | +46.6% | 98.14% | +45.6% |
| (90, 30) | 99.12% | +43.9% | 98.09% | +45.0% |
| (100, 0) | 97.71% | −4.2% | 97.59% | +42.6% |
| (120, 0) | 97.88% | +39.5% | 98.41% | +39.4% |
| (145, 20) | 97.38% | +52.9% | 94.39% | −2.6% |
| (150, 30) | 94.36% | −522.4% | 94.73% | −66.4% |

![Accuracy and skill at each XY and lead across the two familiar surfaces](material_axis_results/positions_by_xy.png)

## B. Unseen duct tape

All 37 coordinates and every tested angle appeared during training on both permitted surfaces. The model saw no tape data in fitting, scaling or validation. It still receives 30 observations on each new grasp. It beat persistence at all 30 leads and at 35 of 37 positions. Overall MSE fell from 0.003893 to 0.002213.

| Grasps | Windows | Accuracy | Persistence accuracy | Skill | Frame 30 skill | Grasps improved |
|---:|---:|---:|---:|---:|---:|---:|
| 410 | 61,646 | 98.14% | 96.90% | +43.1% | +41.8% | 389/410 |

![Tolerance accuracy on duct tape at familiar positions and angles](material_axis_results/tape_accuracy.png)

![Positive prediction skill on tape across the entire horizon](material_axis_results/tape_skill.png)

![Typical and high-change examples on duct tape, including the true and predicted future](material_axis_results/tape_trajectories.png)

## Unseen object and material

The metal bar changes the object as well as the surface. Skill fell below zero at frame 9, briefly recovered at frame 10 and stayed negative after that. Although the model improved 272 of 340 grasps, overall MSE rose from 0.007213 to 0.009657. The metal result cannot isolate a material effect.

| Grasps | Windows | Accuracy | Persistence accuracy | Skill | Frame 30 skill | Grasps improved |
|---:|---:|---:|---:|---:|---:|---:|
| 340 | 51,022 | 97.55% | 95.98% | −33.9% | −34.3% | 272/340 |

![Tolerance accuracy on the unseen metal object and material](material_axis_results/metal_accuracy.png)

![Frame-by-frame skill on the unseen metal object and material](material_axis_results/metal_skill.png)

![Typical and high-change trajectories on the metal bar](material_axis_results/metal_trajectories.png)

## Timing and coverage

The scored windows cover 1,050 grasps. Timestamps increase within every grasp. Median frame intervals range from 9.90 to 9.92 ms. The median elapsed times to frame 30 were 299.88 ms for bare wood, 299.61 ms for paper, 299.62 ms for tape and 300.02 ms for metal. We retained all 144 gaps over 20 ms and scored by frame order. The 10–300 ms scale is nominal. None of the 120 condition-by-lead scores or individual position-by-lead scores had a zero denominator. Aggregating the [individual trial scores](material_axis_results/trials.csv) by window count reproduced the reported errors and accuracies for each condition.

## How to read the figures

Each curve uses every stride-one, within-grasp window, 30 observed frames, 30 future frames and 72 channels. Persistence repeats each channel’s final observed value. Panels share scales across tests. All scores use the final fit’s training means and population standard deviations. Windows overlap, so the counts describe coverage and do not represent independent samples.

- **Accuracy** counts individual readings with absolute error ≤ 0.1 training SD for their channel. The [dataset archive](https://zenodo.org/records/17336134) and [authors’ documentation](https://github.com/ARQ-CRISP/slip_detection_dataset_2025) supplied no calibrated per-channel tolerance that we could identify. This proxy was [fixed before scoring](material_axis_results/plan.md). Quiet channels can make both forecasts look accurate.
- **Skill** is 100 × (1 − model MSE / persistence MSE). It compares squared errors on the same windows and channels at each lead. Zero means a tie, with negative values below the line. Overall skill uses the ratio of summed errors across all 30 leads. The CSVs leave skill blank and set `zero_denominator=1` when persistence error is zero.
- **Traces** show the windows nearest the 50th and 95th percentiles of RMS change from the last reading across 30 × 72 future targets within each condition. Each trace shows the taxel and axis with the largest RMS change in that window. Ties use manifest order, then the lowest channel index. Selection never uses forecast error. These are examples of typical and large **changes**, which may be easy or hard to predict.

## Which weights were eligible

The [earlier T1 + T3 models](AXIS.md) used 500 duct-tape grasps in training. All three saved scalers match the original mixed training pool. The [earlier wood-only study](MATERIALS.md) used an independent-channel Transformer. We reused the [frozen split](material.py) and trained T1 + T3 from scratch. The [provenance audit](material_axis_results/provenance.json) records the prior checkpoint hashes, split hashes, group assignments and trial counts.

1. Seed 42 reproduces the ten held-out XY coordinates, keeping all angles, repetitions and wood surfaces grouped. The 120 duct-tape trials at these coordinates would combine both shifts, so they are excluded. The brush and cans contribute no training or test data here.
2. Within the remaining 37 coordinates, seed 43 selects (0, 15), (45, 30), (60, 30) and (85, 25) for validation. Selection uses 925 training grasps with 138,769 windows and 100 validation grasps with 14,837 windows. Only the 193,344 training frames determine that stage’s scaler. Epoch 6 gave the earliest minimum validation MSE of 0.000921 across epochs 1–20, down from 0.001456 at epoch zero.
3. Reset the optimiser and weights, then train six epochs on all 1,025 permitted grasps, 153,606 windows. The final scaler uses all 214,081 training frames. This restores every matching pose for the tape test. Both fits use seed 42, width 24, 12,876 parameters, AdamW at 0.001, weight decay 0.0001, batch 256 and gradient norm clipping at 1.0. T1 mixes XYZ within each taxel. T3 adds the current reading.
4. Verify the manifest, roles, two configurations, validation choice, refit history, scaler and timestamp hash before scoring. Use the [same frozen weights](material_axis_results/material_t13.npz) for every condition. This is one seed on an existing benchmark. The architecture was chosen from an earlier mixed-material study, so broader claims need fresh data.

![Training and validation loss during duration selection and the training curve of the final refit](material_axis_results/learning.png)

[Selection history](material_axis_results/selection/curve.jsonl) · [Final fit](material_axis_results/refit/curve.jsonl) · [Trial scores](material_axis_results/trials.csv) · [Position scores](material_axis_results/by_xy.csv) · [Position by lead](material_axis_results/positions.csv) · [Per-lead curves](material_axis_results/leads.csv) · [Traces](material_axis_results/trajectories.csv) · [Timing](material_axis_results/lead_times.csv) · [Summary](material_axis_results/summary.json) · [Checksums](material_axis_results/artifacts.sha256)

## Reproduction

From the repository root, use the [original data preparation](RUNS.md) to create `data/raw.npy` and `data/ms.npy`. The training machine independently rebuilt these from the public Zenodo archive and matched the expected signal and manifest hashes. Use PyTorch 2.8.0 with CUDA 12.8 for training. The saved predictions were evaluated with PyTorch 2.5.1 on CPU. To regenerate just the figures, run the last command using the committed tables and histories.

```bash
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=4
python3 -m unittest test_material_axis test_material_axis_eval
python3 material_axis.py check
python3 material_axis.py score
python3 material_axis_plots.py
```

To retrain in a fresh working copy, keep the previous studies’ weights and metadata, and start with an empty `material_axis_results/` directory. On a CUDA GPU, set `GPU_RATE` to the hourly price and `STOP_AT` to a Unix cutoff in seconds. Run `python3 material_axis.py train` with CUDA visible, then run the CPU commands above. Release rented hardware separately. The training cutoff only stops the script.
