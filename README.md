# DENSE Physics Learning

## Research objective

Investigate whether self-supervised prediction of future tactile observations produces representations of contact dynamics, friction-related behaviour and grasp stability. Start with a small recurrent forecasting model, then conduct controlled experiments on temporal context, forecast horizon, stride, network capacity and physical generalisation.

**Status:** Proposed research; no training results yet.

## Dataset

- Paper: [Let's DENSE](https://www.nature.com/articles/s44182-025-00055-y)
- Data: [Zenodo](https://zenodo.org/records/17336134)
- Reference code: [Original repository](https://github.com/ARQ-CRISP/slip_detection_dataset_2025)

Target the entire original dataset: approximately 2,100 recorded grasp trials, 210 configurations, seven objects and 420,000 frames at nominally 100 Hz, with 24 three-axis sensing units (72 channels per frame). These counts are estimates until the archive is audited. Include all available repetitions, but do not count identical trials duplicated in derived dataset variants.

### Data audit and split

1. Verify archive structure, trial identities, sensor/channel ordering, timestamps, sampling intervals, actual sequence lengths, labels, metadata and missing data.
2. Report unique trial and frame counts, duplicates and exclusions; do not silently discard records.
3. Use a 90/10 outer development/evaluation split, holding out the entire metal bar (140 trials, Test B: unseen object) and seven complete grasp configurations from the six remaining objects (70 trials, Test A: unseen positions). Proposed counts below are contingent on confirming the archive. Preserve all repetitions and avoid splitting physically equivalent positions across groups. Select spatial holdouts deterministically using actual position metadata, with contiguous regions where possible. Freeze both test manifests before training. Within the 90% development pool, use a small grouped inner validation split for early stopping and hyperparameter selection; after fixing the training schedule, refit on all 1,890 development trials. Never use either outer test set to tune the model.
4. Fit per-channel normalisation on training trials only. Preserve raw measurements and compare raw normalisation with initial-grasp subtraction in a later ablation.
5. Compute training-only autocorrelation, spectral density, tactile change magnitude and persistence errors. Analyse axes and grasp phases separately.
6. Generate windows after splitting. Never cross trial boundaries. Save split manifests and reproducible seeds.

### Outer evaluation split (proposed)

| Object | Development pool | Test A: unseen positions | Test B: unseen object |
|---|---:|---:|---:|
| Brush | 310 | 10 | 0 |
| Soda can | 130 | 10 | 0 |
| Metal bar | 0 | 0 | 140 |
| Cardboard can | 490 | 20 | 0 |
| Bare wood | 320 | 10 | 0 |
| Wood + baking paper | 320 | 10 | 0 |
| Wood + duct tape | 320 | 10 | 0 |
| Total | 1,890 (90%) | 70 (3.33%) | 140 (6.67%) |

The held-out metal bar is an unseen object, not necessarily an entirely unseen material class (other objects may also contain metal). Report both test sets separately and treat the seven held-out spatial configurations as a small evaluation sample. The allocation is conditional on verifying the dataset inventory. An expanded leave-one-surface/object-out evaluation can follow, including matched wooden bars with distinct coatings; do not claim broad material generalisation from a single held-out object.

## Experiment A: full-scale GRU baseline

| Setting | Value |
|---|---|
| Input | 50 consecutive frames, 72 channels |
| Forecast | Next 10 consecutive frames, 72 channels |
| Stride | 1 frame |
| Encoder | GRU(72, 128), single layer, batch_first=True |
| Latent | Final hidden state, 128 dimensions |
| Decoder | Shared Linear(129,128), GELU, Linear(128,72) |
| Trainable parameters | 103,496 |
| Objective | Mean squared error over all forecast steps and channels |
| Optimiser | AdamW |
| Learning rate | 0.001 |
| Weight decay | 0.0001 |
| Batch size | 256 |
| Epoch limit | 100 |
| Early stopping | 10 epochs, validation MSE |
| Gradient clipping | Global norm 1.0 |
| Precision | BF16 if supported and numerically reliable; otherwise FP32 |
| Initial seed | 42 |
| Hardware | Single RTX 4090 |

The decoder receives the final GRU hidden state concatenated with a normalised forecast step k/50, with k = 1,...,10 for Experiment A. Decode all ten steps in parallel using shared weights. Keep the divisor fixed across forecast-horizon ablations. Output shape is [B, 10, 72]. Verify the parameter count programmatically.

For a trial containing T frames, the number of windows is `max(0, floor((T - I - H) / S) + 1)`, where I is context, H is horizon and S is stride. If every trial has 200 frames, the baseline produces 296,100 windows before splitting, approximately 266,490 windows in the 90% development pool before inner validation, 9,870 windows in Test A and 19,740 windows in Test B. Report actual counts from the manifest. Use lazy indexed windows rather than storing redundant copies; shuffle training windows each epoch. No object identity, slip labels, mass, friction or grasp-position inputs during pretraining. No explicit physical constraints or classification loss in V1.

## Baselines and metrics

Compare with last-frame persistence, constant-velocity extrapolation, regularised linear forecasting and a feedforward MLP. Use equivalent splits, input windows and target timestamps. Tune baseline settings using validation only.

Report normalised MSE/MAE, forecast error by lead, per-axis and per-object errors, improvement over persistence, high- versus low-dynamics errors, learning curves, example trajectories and spatial taxel plots. Define dynamics strata from training-only thresholds. When persistence MSE is nonzero, report skill = 1 - MSE_model/MSE_persistence.

A 50-frame context starts forecasting after the nominal early lifting phase. Use shorter contexts to examine early dynamics, and compare matched target timestamps and common forecast leads. Grasp-level slip labels are not slip-onset timestamps.

## Controlled experiment sequence

| ID | Variable | Configurations |
|---|---|---|
| A | Baseline | 50 -> 10, GRU-128, stride 1 |
| B | Hidden dimension | 32, 64, 128, 256, 512 |
| C | Input length | 4, 10, 20, 50, 100 frames |
| D | Prediction horizon | 5, 10, 25, 50 frames |
| E | Stride | 1, 2, 5, 10 |
| F | Architecture | GRU, LSTM, temporal CNN, MLP |
| G | Objective | MSE vs MSE + temporal difference loss |
| H | Representations | Frozen encoder probes and controls |
| I | Generalisation | Leave-one-object-out evaluation |

Keep remaining variables fixed within each ablation. Use all eligible training windows at the designated stride. For stride comparisons, report equal-epoch and equal-optimisation-step results. Screen configurations with one seed, then repeat finalists with at least three seeds. Keep test data untouched during model selection. Report grouped trial-level uncertainty, not confidence intervals treating overlapping windows as independent.

## Physical representation investigation

Freeze each trained encoder. Evaluate simple downstream probes for grasp-level slip, mass, friction and grasp position only where metadata permits. Compare against randomly initialised encoders, raw tactile history and engineered statistical features. In leave-one-object-out experiments, exclude the held-out object from all pretraining, normalisation and hyperparameter selection.

Mass and friction probes are exploratory: only seven objects are available, and physical properties may be confounded with object identity. Good forecasting or a successful probe does not by itself establish discovery of a physical law. Assess whether the learned representation predicts meaningful dynamics beyond persistence and transfers to new physical conditions.

## Implementation and budget

Suggested layout:

```text
configs/
  gru128_full.yaml
src/
  data.py
  models.py
  train.py
  evaluate.py
  baselines.py
  probes.py
scripts/
  audit_dataset.py
  run_ablations.py
tests/
results/
README.md
```

Keep raw data, large checkpoints and credentials out of version control. Document downloading and preprocessing, dependencies, seeds and commands. Write tests for channel ordering, decoder shape, parameter count, sequence boundaries, splits and normalisation leakage. Conduct a short sanity check before the first full-scale run; do not use subset runs as research results.

Benchmark epoch duration, GPU utilisation and VRAM. Total compute cap: $100; prioritise full-scale baseline and comparisons before expanding the sweep. Save the best inner-validation checkpoint and machine-readable logs for every run. After selecting the final settings using inner validation, refit on the complete 90% development pool for the selected training duration and evaluate the locked outer tests. Do not claim a measured runtime before benchmarking.

## References for model selection

- [Action Conditioned Tactile Prediction, RSS 2022](https://www.roboticsproceedings.org/rss18/p070.html)
- [Empirical Evaluation of Gated Recurrent Neural Networks, 2014](https://arxiv.org/abs/1412.3555)
- [An Empirical Evaluation of Generic Convolutional and Recurrent Networks for Sequence Modeling, 2018](https://arxiv.org/abs/1803.01271)
- [Are Transformers Effective for Time Series Forecasting?, 2023](https://arxiv.org/abs/2205.13504)

## Codex first task

Implement the dataset audit and reproducible splits, then Experiment A and persistence/linear baselines. Report dataset audit findings, actual window counts, model parameter count, validation performance, throughput and observed training costs before expanding the ablations. Keep this project independent of DexSkills and SUSD.
