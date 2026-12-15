# Does joint attention help forecast 50 tactile frames?

**T1 + T3 had lower mean squared error on both tests.** It won all three seeds at unseen positions. On duct tape, the joint Transformer won two seeds, but its larger loss on seed 43 reversed the average. The joint Transformer reached its lowest validation error after one epoch on every seed and then overfit.

[**A · Unseen positions on five familiar objects**](video_results/positions/README.md) &nbsp; · &nbsp; [**B · Unseen duct tape at familiar poses**](video_results/tape/README.md)

Both galleries show 30 observed frames and the next 50 readings for the same taxel, with X, Y and Z in sensor counts. The 12 examples in each gallery use seed 42. The scores below use every eligible window and seeds 42, 43 and 44. Lower MSE is better. Positive skill means lower MSE than repeating the last reading.

## [A · New positions](video_results/positions/README.md)

**T1 + T3 wins on mean squared error.** The paired difference (joint minus T1 + T3) was 0.005199 ± 0.004840 overall and 0.014712 ± 0.012141 at frame 50. Values after ± give the sample SD across three seeds.

| Predictor | MSE | MSE at 50 | Skill | Accuracy ±0.05 SD | Reference ±0.10 SD |
|---|---:|---:|---:|---:|---:|
| Joint Transformer | 0.033377 | 0.073394 | -11.49% | 92.92% | 96.22% |
| T1 + T3 | 0.028179 | 0.058683 | +5.87% | 93.90% | 96.77% |
| Persistence | 0.029937 | 0.064094 | 0.00% | 92.50% | 95.87% |

[12 XYZ trajectories](video_results/positions/README.md#paired-trajectories) · [Accuracy and skill by lead](video_results/positions/README.md#lead-curves) · [Per-seed comparison](video_results/positions/README.md#paired-errors) · [Failure cases](video_results/positions/README.md#failure-cases)

T1 + T3 reduced mean error by **15.6%** relative to the joint model and beat persistence at every lead. The joint model beat persistence for the first 17 frames and fell behind from frame 18 onwards. The [object breakdown](video_results/positions/README.md#error-by-object) shows that the joint model did better than T1 + T3 on both cans but worse on the brush and both wood surfaces. In [A10](video_results/positions/A10.png), both models miss a sudden drop of 12,688 counts in the Coke can’s Z trace.

## [B · New material](video_results/tape/README.md)

**T1 + T3 wins on mean squared error.** The paired difference (joint minus T1 + T3) was 0.000515 ± 0.001727 overall and 0.000452 ± 0.003497 at frame 50. Values after ± give the sample SD across three seeds.

| Predictor | MSE | MSE at 50 | Skill | Accuracy ±0.05 SD | Reference ±0.10 SD |
|---|---:|---:|---:|---:|---:|
| Joint Transformer | 0.006886 | 0.018544 | +40.20% | 93.81% | 96.78% |
| T1 + T3 | 0.006370 | 0.018093 | +44.68% | 94.61% | 97.15% |
| Persistence | 0.011515 | 0.029605 | 0.00% | 92.65% | 95.81% |

[12 XYZ trajectories](video_results/tape/README.md#paired-trajectories) · [Accuracy and skill by lead](video_results/tape/README.md#lead-curves) · [Per-seed comparison](video_results/tape/README.md#paired-errors) · [Failure cases](video_results/tape/README.md#failure-cases)

T1 + T3 reduced mean error by **7.5%** relative to the joint model. The joint model won on seeds 42 and 44 and on 208 of 390 grasps when averaging each grasp’s error across seeds. Its loss on seed 43 was larger than its two gains combined. Both models beat persistence at every lead on average, though both lost to persistence on 32 individual grasps. In [B02](video_results/tape/B02.png) both missed most of a 2,870-count decline in Z. In [B11](video_results/tape/B11.png) the joint model tracked Z more closely but missed the fall in Y.

## Learning curves

![Training and validation loss by model and seed](video_results/learning.png)

All three joint runs reached their lowest trained validation MSE in epoch 1. The network continued to reduce training error while validation error rose sharply. For seed 42, training MSE fell from 0.02185 before fitting to 0.00924 after one epoch and 0.00405 at epoch 11. Validation MSE went from 0.08631 to 0.04725 and then 0.66418. For seed 43, even its best trained epoch was worse than persistence on validation. The frozen rule chooses among trained epochs only. Each circle marks the checkpoint used for **both** tests.

## Matched comparison

We use the dataset’s sensor-1 taxel-major channel order as XYZ, following the [original data audit](RUNS.md). We did not independently verify the hardware axis orientations.

The [joint model](video_model.py) groups each taxel’s 30 observed XYZ differences, including an initial zero, into six five-frame patches. Each patch passes through a shared 15→64 projection with learned taxel and time embeddings and the last XYZ level. Two encoder blocks with four heads and a 64→128→64 feedforward layer attend over all 144 observed tokens. A shared 384→150 head reads each taxel’s six tokens in order. The linear difference branch and scaled residual start at zero, so the initial output exactly repeats the last reading. The output shape is `[batch, 50, 24, 3]`.

We checked the [issue #4 split](material_axis_results/plan.md) and [assignments and counts](video_results/video_42/config.json) before fitting. Each pass used all 318,303 stride-one windows in 2,435 grasps on bare wood, baking paper on wood, both cans and a brush. Only their 510,668 frames determined the 72 channel means and SDs. Validation used 14,414 windows in 110 separate grasps. No window crosses a grasp boundary.

* A holds out every angle and repetition at 14 position groups. The wood surfaces share ten withheld coordinates. There are 44,246 windows from 340 grasps.
* B holds out duct tape entirely and tests it at positions **and** angles seen on both wooden training surfaces. There are 50,827 windows from 390 grasps at 35 position groups. We excluded 120 tape grasps at new locations, 20 at validation locations and all 340 metal grasps.

Both models used the same shuffled windows per seed, FP32, AdamW, a batch size of 256, 1,244 updates per epoch, a maximum of 30 epochs and patience of ten. Selection used the earliest minimum validation MSE over all 50 leads. We verified the [original T1 + T3 seed 42](material_axis_results/material_t13.npz) against its SHA-256, configuration, statistics and history. We trained the other five models afresh. CPU replay checked every validation lead for each selected checkpoint and reproduced the original seed-42 and persistence test curves at the old tolerance.

### How to read the scores

MSE averages squared errors in training SD units within each test, across channels, windows and the indicated leads. Skill equals 100 × (1 − MSE / persistence MSE). The lead curves retain negative values and flag zero denominators. Each scalar counts as accurate if its absolute error is at most 0.05 times that channel’s training SD. We applied the 0.10 reference threshold to the same errors. We use these thresholds as accuracy measures. We found no per-channel noise calibration in the dataset documentation.

[Selection code](video_examples.py) ranks histories within each condition by RMS change over 29 observed transitions and 72 standardised channels. Each gallery has four examples near each of the 5th, 50th and 95th percentiles. The [frozen IDs](video_results/examples.json) include the four previous examples. Each set spans 12 grasps, 12 coordinates and 11 taxels. The notes on individual charts describe seed-42 examples after scoring.

The joint model has 7.91 times as many trainable parameters. This comparison cannot isolate the effect of attention from capacity. Overlapping windows share readings, these splits have been examined previously, and duct tape represents one held-out surface. The SDs describe variation across training seeds. Transfer to additional materials remains untested.

## Compute

| Model | Seed | Parameters | Selected / run epochs | Updates | Validation MSE | Fit minutes | Windows/s | Device |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| T1 + T3 | 42 | 16,356 | 5 / 15 | 18,660 | 0.037686 | 19.2 | 5,485 | NVIDIA GeForce RTX 4090 |
| Joint Transformer | 42 | 129,344 | 1 / 11 | 13,684 | 0.047247 | 2.1 | 37,023 | NVIDIA GeForce RTX 4090 |
| T1 + T3 | 43 | 16,356 | 2 / 12 | 14,928 | 0.038496 | 7.0 | 12,256 | NVIDIA GeForce RTX 4090 |
| Joint Transformer | 43 | 129,344 | 1 / 11 | 13,684 | 0.092804 | 2.1 | 37,926 | NVIDIA GeForce RTX 4090 |
| T1 + T3 | 44 | 16,356 | 3 / 13 | 16,172 | 0.036175 | 8.0 | 11,549 | NVIDIA GeForce RTX 4090 |
| Joint Transformer | 44 | 129,344 | 1 / 11 | 13,684 | 0.037529 | 1.9 | 40,885 | NVIDIA GeForce RTX 4090 |

Fit time includes the fixed-weight evaluations. Throughput covers training updates alone. The seed-42 T1 + T3 row is historical. Two temporary RTX 4090s trained the five new fits. A [local MPS attempt](video_results/local_attempt/video_42.log) stopped after two epochs when the rentals became available. We restarted that seed from scratch on the same hardware as the others and excluded the partial run from every comparison.

Rental time totalled 24.54 GPU-minutes including setup, downloads and verification. Runpod billed **$0.37** for the five new fits, including setup and retrieval. The two GPUs cost $0.89 per hour each, plus prorated storage. Both pods and the shared volume were removed after verifying the files. The [rental record](video_results/runtime.json) distinguishes the wall-time estimate from posted charges.

[Issue #5](https://github.com/Brysonzhang1215/dense-physics-learning/issues/5) · [Frozen plan](video_results/plan.md) · [Reproduce or verify](video_results/reproduce.md) · [Checkpoint hashes and compute](video_results/compute.csv) · [All seed scores](video_results/metrics.csv) · [Paired differences](video_results/paired.csv) · [Trajectory data](video_results/trajectories.csv) · [File checksums](video_results/artifacts.sha256)
