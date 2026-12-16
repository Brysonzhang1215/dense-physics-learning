# DENSE Physics Learning

## Research objective

Investigate whether self-supervised prediction of future tactile observations produces representations of contact dynamics, friction-related behaviour and grasp stability. Start with a small recurrent forecasting model, then conduct controlled experiments on temporal context, forecast horizon, stride, network capacity and physical generalisation.

**20M · Removing sensor 12 Y** · [Matched comparison](Y12.md) · [72 trajectory graphs](y12_results/gallery/README.md) · [Learning curves](y12_results/comparison.png) · [Scores](y12_results/tables.md)

**1M, 5M and 20M · 30→50 Channel Transformers** · [Comparison](TWENTY.md) · [72 trajectory graphs](twenty_results/gallery/README.md) · [Learning curves](twenty_results/comparison.png) · [Scores](twenty_results/tables.md)

**1M vs 5M · 30→50 Channel Transformers** · [Comparison](FIVE.md) · [72 trajectory graphs](five_results/gallery/README.md) · [Learning curves](five_results/comparison.png) · [Scores](five_results/tables.md)

**1M-parameter 30→50 Transformer** · [Experiment](MILLION.md) · [Learning curves](million_results/comparison.png) · [All 24 examples](million_results/gallery/README.md) · [Results by split](million_results/tables.md)

**30→50 Transformer capacity** · [Width study](WIDTH.md) · [Training and validation curves](width_results/comparison.png) · [Training forecasts](width_results/training_xyz.png) · [Validation forecasts](width_results/validation_xyz.png)

**30→50 grasp context and dynamics loss** · [Four-model study](GRASP.md) · [Unseen positions](grasp_results/positions/README.md) · [Unseen duct tape](grasp_results/tape/README.md) · [Means and sample SD](grasp_results/tables.md)

**30→50 Channel Transformer** · [Transfer results and training curves](TRANSFER.md) · [New positions](transfer_results/positions/README.md) · [Unseen duct tape](transfer_results/tape/README.md) · [Predict from raw readings](transfer_results/reproduce.md#predict-from-raw-sensor-readings)

**30→50 overfitting follow-up** · [Learning curves, validation and transfer results](REGULARIZATION.md) · [Load a regularized checkpoint](regularized_results/reproduce.md#use-the-selected-model)

**30→50 joint tactile Transformer** · [Results and learning curves](VIDEO.md) · [12 XYZ charts at unseen positions](video_results/positions/README.md) · [12 XYZ charts on unseen duct tape](video_results/tape/README.md)

**Earlier results** · [30→50 comparison across 22 fits](AXIS50.md) · [30→50 T1 + T3 on five objects and unseen duct tape](MATERIAL_AXIS.md) · [30→30 cross-axis attention and tactile state](AXIS.md) · [30→30 and 30→50 Transformers](LONG30.md) · [Earlier material tests](MATERIALS.md) · [Transformer vs shared MLP](TRANSFORMER.md) · [Learning curves, debugging and trained models](LEARNING.md) · [Original GRU screen](RUNS.md)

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

## First two full-scale runs

Run these configurations first, using the same frozen split manifests, inner-validation procedure, preprocessing, architecture, optimiser, seed and evaluation code.

| Run | Context | Forecast | Stride | Hidden | Development windows (estimated) |
|---|---:|---:|---:|---:|---:|
| A: GRU-128-50x25 | 50 | 25 | 1 | 128 | 238,140 |
| B: GRU-128-30x10 | 30 | 10 | 1 | 128 | 304,290 |

Both runs cover all eligible windows in their respective training partitions. Use 90% of all trials for the development pool and final refit; keep the 10% outer evaluation untouched during debugging and model selection. The counts assume 1,890 development trials of 200 frames each, before inner validation.

These two configurations change both context and horizon, so treat their comparison as an initial configuration screen, not an isolated causal ablation. Later add 50→10 or 30→25 to isolate either variable. At matched forecast origins compare leads 1–10; report Run A's leads 11–25 separately. Report each run's full native coverage separately as well.

### Shared training settings

| Setting | Value |
|---|---|
| Input | A: 50 frames; B: 30 frames; 72 channels |
| Forecast | A: next 25 frames; B: next 10 frames; 72 channels |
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

The decoder receives the final GRU hidden state concatenated with a normalised forecast step k/50, where k = 1,...,25 for Run A and k = 1,...,10 for Run B. Decode all future steps in parallel with shared weights. Keep the divisor fixed across forecast-horizon ablations. Input shapes are [batch,50,72] and [batch,30,72]; output shapes are [batch,25,72] and [batch,10,72]. Verify the identical parameter count of 103,496 programmatically.

For a trial containing T frames, the number of windows is `max(0, floor((T - I - H) / S) + 1)`, where I is context, H is horizon and S is stride. If every trial has 200 frames, Run A produces 264,600 windows overall (238,140 development, 8,820 unseen-position test, 17,640 unseen-object test). Run B produces 338,100 windows overall (304,290 development, 11,270 unseen-position test, 22,540 unseen-object test). Counts are estimates before inner validation. Report actual counts from the manifest. Use lazy indexed windows rather than storing redundant copies; shuffle training windows each epoch. No object identity, slip labels, mass, friction or grasp-position inputs during pretraining. No explicit physical constraints or classification loss in V1.

## Baselines and metrics

Compare with last-frame persistence, constant-velocity extrapolation, regularised linear forecasting and a feedforward MLP. Use equivalent splits, input windows and target timestamps. Tune baseline settings using validation only.

Report normalised MSE/MAE, forecast error by lead, per-axis and per-object errors, improvement over persistence, high- versus low-dynamics errors, learning curves, example trajectories and spatial taxel plots. Define dynamics strata from training-only thresholds. When persistence MSE is nonzero, report skill = 1 - MSE_model/MSE_persistence.

Both the 50- and 30-frame contexts start forecasting after the nominal early lifting phase if lifting starts at recording onset. Use shorter contexts in later experiments to examine early dynamics, and compare matched target timestamps and common forecast leads. Grasp-level slip labels are not slip-onset timestamps.

## Controlled experiment sequence

| ID | Variable | Configurations |
|---|---|---|
| A | First two runs | 50 -> 25 and 30 -> 10, GRU-128, stride 1 |
| A-control | Isolate context/horizon | 50 -> 10 or 30 -> 25, GRU-128, stride 1 |
| B | Hidden dimension | 32, 64, 128, 256, 512 |
| C | Input length | 4, 10, 20, 50, 100 frames |
| D | Prediction horizon | 5, 10, 25, 50 frames |
| E | Stride | 1, 2, 5, 10 |
| F | Architecture | GRU, LSTM, temporal CNN, MLP |
| G | Objective | MSE vs MSE + temporal difference loss |
| H | Representations | Frozen encoder probes and controls |
| I | Generalisation | Leave-one-object-out evaluation |

After the initial two-run configuration screen, keep remaining variables fixed within each controlled ablation. Use all eligible training windows at the designated stride. For stride comparisons, report equal-epoch and equal-optimisation-step results. Screen configurations with one seed, then repeat finalists with at least three seeds. Keep test data untouched during model selection. Report grouped trial-level uncertainty, not confidence intervals treating overlapping windows as independent.

## Physical representation investigation

Freeze each trained encoder. Evaluate simple downstream probes for grasp-level slip, mass, friction and grasp position only where metadata permits. Compare against randomly initialised encoders, raw tactile history and engineered statistical features. In leave-one-object-out experiments, exclude the held-out object from all pretraining, normalisation and hyperparameter selection.

Mass and friction probes are exploratory: only seven objects are available, and physical properties may be confounded with object identity. Good forecasting or a successful probe does not by itself establish discovery of a physical law. Assess whether the learned representation predicts meaningful dynamics beyond persistence and transfers to new physical conditions.

## Mandatory debug guardrails and launch gates

### Gate 1 — Dataset integrity (fail closed)

- Audit actual unique trials, frames, sequence lengths, channels, finite values, timestamps and object/position/repetition IDs. Flag discrepancies from the expected inventory; do not silently substitute a subset or invent metadata. If the full archive cannot be reconstructed or holdouts cannot be verified, stop and report the blocker.
- Assert all input/target windows remain within one trial; targets begin exactly one frame after the last input and contain exactly H frames. Use synthetic increasing integer sequences and boundary tests to expose off-by-one bugs for both configurations.
- Assert no trial or complete grasp configuration overlaps development and either outer test; verify the held-out object is absent from development, including preprocessing, statistics and feature fitting. Also assert grouped inner validation is disjoint from inner training.
- Fit and save the scaler using only inner training for selection, then only full development for final refit; assert finite statistics and explicitly handle near-constant channels. Test reversible scaling and check channel order. Save dataset hash, split IDs and window counts.

### Gate 2 — Model and training sanity (before expensive runs)

- Run automated unit tests and one forward/backward step for each configuration. Assert exact shapes, finite outputs/loss/gradients, parameter count 103,496, and that at least one trainable weight changes after an optimiser step. Check loss against an independently computed MSE; do not accidentally broadcast target shapes.
- Use a tiny fixed batch of training windows for a deliberate overfit test with weight decay disabled. Require substantial loss reduction (initial diagnostic target: at least 90% relative to the starting loss, or explain why this target is unsuitable and verify learning with a synthetic predictable sequence). Do not use tiny-batch results as research results.
- Independently verify persistence predictions equal the last observed frame repeated H times, and that a synthetic constant-velocity sequence has near-zero extrapolation error. Test forecast alignment, loss averaging and metric aggregation.
- Test checkpoint save/reload and resume: prediction consistency in eval mode, model/optimiser state, epoch/global step, RNG state, scaler, split identity and config. Ensure runs have distinct IDs and output directories.

### Gate 3 — Full-data launch and runtime protections

- Benchmark a representative set of batches for each model separately and then together, logging VRAM, throughput, estimated epoch cost and dataloader utilisation. Launch the two full-data jobs concurrently only if GPU memory and combined throughput support it; otherwise run sequentially or use separately budgeted GPUs. Never silently reduce data coverage. A change in batch size must be recorded; use gradient accumulation if needed to preserve effective batch size.
- Log training/inner-validation MSE and MAE, per-lead errors, learning rate, pre-clipping gradient norm, clipping frequency, throughput, VRAM, epoch duration and cumulative estimated rental cost. Track number of consumed examples and updates per epoch; the full-data train loader must not drop the final incomplete batch.
- Abort on NaN/Inf in inputs, predictions, loss, parameters or gradients, unrecoverable OOM, corrupted checkpoints, leakage or incorrect target alignment. Save diagnostic context (run ID, step, trial/window indices) before exiting when possible. Do not conceal errors by skipping batches.
- Use gradient clipping at norm 1.0. Flag repeated clipping, sustained loss explosions, stagnant training and validation deterioration for investigation. Check training/validation against persistence after the first epoch and regularly thereafter. Poor baseline-relative performance is a scientific warning, not automatically a code failure; negative findings must be retained.
- Apply early stopping on inner validation with patience 10 and a maximum of 100 epochs. If the model cannot beat persistence, investigate dynamics-specific errors and inspect predictions before expanding the sweep. Do not use outer test data for diagnosis or selecting configurations.
- Keep all experiments within the total $100 rental budget. Calculate cost from measured throughput and the actual rental rate; checkpoint and stop before exceeding the cap. Save checkpoints atomically and keep logs on persistent storage.

### Gate 4 — Evaluation and reporting

- For both runs, report separate inner-validation and locked outer test results after model settings are fixed. Use the same trial-level held-out sets; compare leads 1–10 on identical forecast origins and report all native-horizon metrics separately. Include persistence and linear baselines for each input/horizon configuration.
- Report normalised and raw-unit errors, per-axis/per-lead metrics, persistence skill, high-dynamics errors, static-contact errors, and representative prediction plots with correct timestamps. Log target and prediction variance so a nearly constant-output model is easy to detect. Never count overlapping windows as independent evidence; aggregate trial/configuration metrics.
- Report split and dataset audit summaries, exact config, actual parameter count, seed, optimisation steps, runtime, cost, failures and limitations. Do not equate accurate predictions with discovery of physical laws.

## Implementation and budget

Suggested layout:

```text
configs/
  gru128_50x25.yaml
  gru128_30x10.yaml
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

Implement the dataset audit, reproducible splits and all launch guardrails, then Run A (50→25) and Run B (30→10) with persistence/linear baselines. Run unit tests and tiny-batch sanity checks first; benchmark both jobs before launching full training concurrently if feasible. Report actual window counts, model parameter counts, inner-validation performance, throughput, costs and diagnostic results before expanding the ablations. Refit selected settings on the complete development pool and evaluate the locked tests. Keep this project independent of DexSkills and SUSD.
