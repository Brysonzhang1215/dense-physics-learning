# DENSE · paired RTX 5090 screen

**Persistence won on unseen positions. Ridge regression won on the metal bar.** The 30→10 GRU beat the 50→25 GRU on matching timestamps, yet both produced large errors even when contact changed very little. This single-seed comparison changes context and horizon together. It cannot establish a causal effect of context length or evidence of learned physical laws.

## Matched origins, leads 1–10

Lower normalised MSE is better. Each row uses identical trials, forecast origins and target frames for both models. Both GRUs were selected on validation and refitted independently. The outer tests were scored after selection.

| Split | Origins | Persistence | Ridge A | Ridge B | GRU A | GRU B |
|---|---:|---:|---:|---:|---:|---:|
| Validation | 17,683 | 0.005457 | 0.004893 | 0.003818 | 0.136421 | 0.096569 |
| Unseen positions | 10,168 | 0.008896 | 0.011415 | 0.009264 | 0.526981 | 0.313387 |
| Metal bar | 45,922 | 0.000863 | 0.000497 | 0.000491 | 0.016666 | 0.008149 |

## Full coverage

| Run | Train windows | Validation | Refit windows | Position test | Metal test | Best epoch | Validation GRU MSE | Position GRU MSE | Metal GRU MSE |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| A · 50→25 | 435,305 | 17,683 | 452,988 | 10,168 | 45,922 | 11 | 0.138456 | 0.540059 | 0.018233 |
| B · 30→10 | 547,655 | 22,233 | 569,888 | 12,793 | 57,822 | 3 | 0.116731 | 0.317281 | 0.008191 |

For A alone, leads 11–25 gave GRU MSE of 0.139812 on validation, 0.548777 on positions and 0.019278 on metal. Ridge used a joint multi-output linear map with an unpenalised intercept. Both validation searches selected penalty 1 from 1, 100 and 10,000. The MLP used one 128-unit GELU hidden layer. [Detailed metrics](results/metrics.md) include raw and normalised errors, trial uncertainty, constant velocity and dynamics strata. Files in [A](results/A) and [B](results/B) use A for positions and B for metal in filenames. They include lead, axis, object, variance and trial statistics. Trial means weight each grasp equally. The primary MSE weights each target element equally.

## Diagnostics

The GRUs overfit. Training loss fell while validation loss stalled or rose. On low-change validation windows A scored 0.11966 against persistence at 0.000287, and B scored 0.07623 against 0.000184. On high-change windows A scored 0.16613 against 0.05603 and B scored 0.17713 against 0.01448. The example below shows a sizeable offset from the actual reading on a relatively flat trajectory. It plots the final predicted lead at successive recorded target times. The first validation trial and taxel 0 were used for both examples. The taxel grid shows sensor index order only. A future validation-only test could predict changes from the last observation. No sweep was launched.

![Learning curves and first validation grasp](results/diagnostics.png)

## Inventory and split decision

The [raw HDF5 archive](https://zenodo.org/records/17336134) has **3,755** distinct sensor-1 traces across **349** object poses and **786,948** frames. The original estimate was 2,100 grasps. We included off-grid and rotated poses. Each bare wood pose has 15 repetitions, others 10. The two sensor groups describe the same grasp. We selected sensor1 to match the derived sensor-1 files and 72-channel specification. Sensor2 and derived CSV variants were excluded. HDF5 order is taxel-major with three components interpreted as XYZ following the [authors’ description](https://github.com/ARQ-CRISP/slip_detection_dataset_2025). No independent hardware orientation map was available. Exact raw sensor-1 hashes had no duplicates. No nonfinite values or non-increasing timestamps occurred. Lengths span 163–224 frames. Median interval was 9.91 ms, with 436 gaps above 20 ms. Forecasts use frame order without resampling. The training-only [signal diagnostics](results/signal.json) use nominal 100 Hz for spectra and the first 200 ms as a proxy for lifting.

We prioritised the full metal object and seven intact held-out poses over the estimated ratio. The resulting development set has 3,340 trials (88.95%), with 3,210 for inner training and 130 for validation. Test A has 75 trials and Test B has 340. We grouped by object and XY across angles and pooled the three wood finishes for splitting. Among single-angle positions we reserved the lexicographically highest XY and its nearest neighbour for the cardboard can, and the highest XY elsewhere. Validation uses the lowest eligible positions. [Audit](results/audit.json) · [Frozen trial manifest](results/manifest.json). The manifest's windows field is for the original 50→10 pilot only. Revised runs calculate counts directly from each length and save them in config.json.

## Execution and cost

One Runpod Secure Cloud RTX 5090 in EU-RO-1 ran PyTorch 2.8.0+cu128, FP32, seed 42. Both GRUs have 103,496 parameters. AdamW used learning rate 0.001, weight decay 0.0001, norm limit 1, batches up to 256 and patience 10. Both passed boundary, scaling, shape, backward, overfit and checkpoint continuation tests. An initial resume check attempted cuDNN backward in eval mode. Restoring training mode before the update fixed it. Tiny-batch losses dropped 90.7% and 90.2%.

Solo benchmarks gave 267,707 and 283,608 windows/s. Paired benchmarks gave 199,797 and 196,950 windows/s. Actual mean inner training rates were 206,527 and 203,394 windows/s. Training data were device-resident. Fetch fractions measure host dispatch time. Selection ran 21 and 13 epochs, or 35,721 and 27,820 updates. Refits took 19,470 and 6,681 updates. Both GRUs started within 0.01 s of each other. Selection and refit together finished in 67 s. Five-second GPU samples during that interval peaked at 4,163 MiB. The pod ran from approximately 15:57:48 to 16:06:45 UTC on 13 December 2026 including setup, earlier pilot, checks and evaluation. At $1.39/h this is about **$0.21** plus under $0.001 of prorated 10 GB storage. Concurrent per-job estimates overlap. Billing records were pending at teardown. Pod and volume deletion were verified.

## Reproduction

Use a fresh checkout and Python 3.12 with CUDA-compatible PyTorch. Preserve existing results separately before rerunning. The raw array hash is pinned in run.py. The manifest must reproduce exactly. Checkpoints and raw arrays stay local. The original pilot in experiment.py predates the revised gates.

```sh
python -m pip install -r requirements.txt
mkdir -p data
curl -fL https://zenodo.org/records/17336134/files/Lets_Dense_2025_h5py_files.zip -o data/raw.zip
python audit.py
python diagnostics.py
python -m unittest -v test_run
bash benchmark.sh
# Check paired throughput, peak memory and remaining rental time before training.
export STOP_AT=$(($(date +%s)+15000))
python run.py A fit & a=$!
python run.py B fit & b=$!
wait "$a" && wait "$b" || exit 1
python evaluate.py A val && python evaluate.py B val || exit 1
# Freeze choices before opening either outer test.
python evaluate.py A outer && python evaluate.py B outer || exit 1
python report.py
```

STOP_AT is an emergency training deadline checked every 100 updates. It does not cancel a rental. Release billable resources separately. The run used manual benchmark review, monitoring and teardown. Full logs and both best and refitted checkpoints were downloaded and SHA-256 verified. The local checksums include untracked binary files.
