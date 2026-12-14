# How the 30-frame comparisons were run

[Results and interpretation](AXIS.md)

## Protocol

The [issue](https://github.com/Brysonzhang1215/dense-physics-learning/issues/3) fixes the 30 observed frames, 30 predicted frames and 72 taxel-major XYZ channels. The [audit](axis_results/preflight_cuda.json) checked 483,455 stride-one training windows from 3,210 grasps and 19,633 validation windows from 130 other grasps at eight position groups. Window starts stay inside each trial. Wood variants at the same XY stay together. All 672,845 training frames determine the channel means and population SDs. No material, slip, object or position labels enter the network.

Each Transformer starts from exact persistence, then learns a linear correction from the 29 observed differences plus a nonlinear correction scaled by their per-channel RMS. The temporal block uses six patches of five, width 24, three heads and a width-48 feed-forward layer. All fits start from scratch. T1 mixes XYZ within a taxel and patch using a second pre-norm attention residual with a zero-initialised output and no extra FFN. T3 adds a linear embedding of the last observed standardised level to each patch. The shared MLP uses two width-64 SiLU layers and the same residual construction.

AdamW uses LR 0.001, decay 0.0001, norm cap 1, batch 256 in FP32 and 1,889 updates per epoch. The last batch has 127 windows. No accumulation. The validation mean squared error (MSE) over all forecast elements selects the lowest epoch, with patience 10 and a 30-epoch limit. [Full epoch comparisons](axis_results/common_steps.csv) use equal update counts. Every curve includes epoch zero and fixed-weight rescoring on both entire splits. All seeds that qualify under the [development rules](axis_results/plan.md) count in the summary. Each bootstrap resamples eight entire positions in paired draws, retains their window counts and compares seed-averaged errors. The 4,000-draw intervals are descriptive because these same positions selected the checkpoints.

### How to read the diagnostics

[Per-run results](axis_results/diagnostics) give all 30 leads, tolerance accuracy (fraction of scalar errors within each cutoff), axes, taxels, grasps and positions. Change R² centres the pooled future-minus-last target. Direction compares signs for absolute changes above 0.01830, the median training RMS of the final observed step. A zero change prediction counts as incorrect there. The training median of each window’s future MSE relative to persistence (0.001026) separates low and high movement. An abrupt window exceeds the training 90th percentile of the largest single-step RMS during the forecast (0.08640). High offset means the last observed RMS exceeds 1.31260. Future-dependent labels are used only for analysis.

The [history comparison](axis_results/neighbors/summary.json) matches each validation window to training examples of the same object and sample offset at another XY. Distance is RMSE over all 30 × 72 inputs, either as measured or after subtracting each last reading. The object’s training median nearest distance defines a close match. A future is divergent when its change RMSE exceeds the 95th percentile for close training pairs. Among 8,605 close last-subtracted matches, 201 had divergent futures. They accounted for 0.017% of the original Transformer's squared error. The 11,028 more distant histories carried 99.66%. These distances also reflect motion, so they cannot isolate irreducible uncertainty. [Inspect the pairs](axis_results/neighbors/examples.png).

## Confirmation plan

Keep the scored outer and material splits retired. Freeze weights, scaler, comparators and stride-one evaluation before collecting fresh positions. For a new study, predeclare ten unseen XY positions on each of two familiar objects and ten on one new material, with ten independent grasps per position. Record every eligible trial, keep all material variants sharing XY together and log exclusions before scoring. Evaluate once and report MSE, raw RMSE and paired position intervals separately by stratum. Results on one new material would apply to that material only.

## Recurrent check

T5 replaces only the nonlinear direct head. A 144→16 linear map and tanh initialise the GRU from the six encoded patches of each channel. For 30 steps it receives a constant one, with no teacher forcing or future observations. Input weights act as gate biases, with the update gate initialised to +2. A shared, initially zero 16→1 readout predicts RMS-scaled changes relative to the last observation. The original direct linear residual stays. Every selected rollout was finite. See the per-lead hidden maxima, predicted change maxima and RMS in each T5 diagnostic.

The [400-step check](axis_results/failed_400/t5_42_solo.log) failed on the two real training windows and then on the synthetic ramp. Only for T5, the diagnostic allowance was raised to 4,000 steps. The real pair still failed for all three seeds. The existing synthetic fallback reduced loss by 90% in 427, 432 and 426 steps and passed checkpoint and optimiser resume checks. No failed weights carried forward. The other architectures passed the real pair check.

## Hardware and timing

Runpod Secure Cloud, RTX 4090, PyTorch 2.8.0 + CUDA 12.8. Each benchmark synchronises CUDA around 512 measured updates after 15 warm-ups. Peak GiB is PyTorch-allocated memory for one process. Throughput and fit time below are for seed 42 and reflect other active jobs. Epoch lists follow seeds 42, 43, 44 in order.

| Seed 42 | Windows/s | Peak GiB | Training minutes | Best epochs | Final epochs |
| --- | ---: | ---: | ---: | ---: | ---: |
| Transformer | 26,611 | 1.22 | 18.8 | 19, 23, 8 | 29, 30, 18 |
| Shared MLP | 60,438 | 0.28 | 4.7 | 19 | 29 |
| T1 · axes | 11,267 | 2.19 | 22.4 | 8, 20, 11 | 18, 30, 21 |
| T3 · state | 28,847 | 1.21 | 10.7 | 2, 3, 2 | 12, 13, 12 |
| T1 + T3 | 11,191 | 2.19 | 10.7 | 1, 6, 6 | 11, 16, 16 |
| T2 · taxels | 23,422 | 1.21 | 5.3 | 1, 3, 9 | 11, 13, 19 |
| T4 · depth | 14,356 | 1.34 | 17.9 | 15, 21, 12 | 25, 30, 22 |
| T5 · GRU | 19,981 | 1.28 | 13.1 | 15, 21, 14 | 25, 30, 24 |

The priority benchmarks ran individually first. In a simultaneous benchmark on one GPU, T1 processed 8,001 and T3 processed 12,609 windows/s. Epoch times include fixed-weight rescoring. Fit minutes do not include tiny diagnostics or final replay. Parallel process times overlap. Use the [rental log](axis_results/runtime.json) for cost. The first 5090 had no usable network connection and did no training.

All 22 selections passed CPU replay on the full validation split. SHA-256 checks covered all 213 returned files before the storage was removed. [Checksums of published results](axis_results/sha256.txt) are relative to the project root.

## Reproduction

Use the [audited dataset and original manifest](RUNS.md). No raw data is included. For inference on a finite array of 30 × 72 raw readings, use the [portable FP32 checkpoints](axis_results/models) with their training scalers.

```python
from axis_weights import load_forecaster

predict = load_forecaster("t1_42")  # or "t13_42"
next_30 = predict(observed_30)      # (30, 72), original sensor units
```

Replay on CPU from the project root. The report uses PyTorch 2.5.1 on CPU. Per-lead validation errors must reproduce the GPU logs within relative tolerance 0.0002.

```bash
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=4
python3 -m unittest test_axis_models test_axis_extensions test_axis_metrics test_axis_neighbors test_axis_replay
python3 axis_eval.py reference shared_42 transformer_{42,43,44} t{1,2,3,4,5,13}_{42,43,44}
python3 axis_channels.py
python3 axis_neighbors.py --baseline axis_results/models/reference.npz
python3 axis_compare.py
python3 axis_plots.py
```

For a new fit use a separate working copy with empty `axis_results/` and the same audited files. Supply the actual hourly rate and a Unix cutoff timestamp on an already provisioned GPU. The cutoff stops training. It does not release a rental. Seed 42 priority runs share a GPU after an isolated benchmark and a concurrent benchmark. Other runs use the single-run command and the same benchmark gate. The commands below run sequentially except for the priority pair. Set a cutoff long enough for your chosen subset and budget. The reported runs overlapped across two GPUs and sometimes shared a GPU. Each process checks the cutoff independently.

```bash
export GPU_RATE=0.89              # adjust to the actual price
export STOP_AT=$(( $(date +%s) + 3600 ))  # example one-hour cutoff, adjust as needed
bash axis_phase.sh benchmark
bash axis_phase.sh pair
bash axis_phase.sh single shared 42
for seed in 42 43 44; do bash axis_phase.sh single transformer "$seed"; done
for kind in t1 t3; do
  for seed in 43 44; do bash axis_phase.sh single "$kind" "$seed"; done
done
# Follow-ups after the priority comparison
for kind in t2 t13 t4 t5; do
  for seed in 42 43 44; do bash axis_phase.sh single "$kind" "$seed"; done
done
```

The initial 400-step T5 failure is archived separately. Current code retains the 90% loss reduction threshold with a 4,000-step diagnostic limit for T5. This diagnostic discards its weights. All scored runs use the same optimiser and schedule. The `best.pt` files include optimiser state for local resume tests. Only portable model weights, scalers, logs, configs, metrics and the illustrative traces are published.
