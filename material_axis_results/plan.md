# Five-object transfer with 30 observations and 50 future frames

The requested 50-frame horizon supersedes the 30-frame horizon in [issue #4](https://github.com/Brysonzhang1215/dense-physics-learning/issues/4). Use one freshly initialised T1 + T3, seed 42. Follow the original position-grouped split for both cans and the brush. On the wood and paper bars with shared coordinates apply the ten MATERIALS.md holdouts. Retain the eight original validation groups across five training objects. An XY group includes every angle and repetition for that object or bar family.

Fit on all 318,303 stride-one training windows from 2,435 trials. Only those 510,668 frames determine the channel means and population SDs. Check all 14,414 validation windows from 110 separate trials at each epoch. Choose the earliest minimum 50-frame MSE among trained epochs with patience 10 and at most 30 epochs. No further fitting. Keep tape and metal out of scaling, updates and selection.

A uses all five familiar objects at 14 held groups (340 grasps, 44,246 windows). B uses tape at the 35 wood XY groups and angles present in fitting (390 grasps, 50,827 windows). Exclude 120 tape trials at held positions and 20 at validation positions, plus all 340 metal grasps. Keep A and B separate throughout. Accuracy counts each channel within 0.1 training SD, a proxy. Skill uses pooled squared errors for each lead. Rank examples by RMS change between consecutive **observed** frames across 29 × 72 differences. Select nearest to the median and 95th percentile in each condition, with manifest order breaking ties. Display the most active observed channel, with the lowest index breaking ties.

## Reproduction

Use the [audited data](../RUNS.md). The pod independently downloaded the original public Zenodo archive and matched the expected signal and manifest hashes. The [configuration](fit/config.json) records all trial counts, group assignments, window counts and the assignment hash. The [history](fit/curve.jsonl) records each training and validation score. Use the [frozen checkpoint](material_t13.npz) on CPU. The last command alone regenerates all six figures from the saved tables.

```bash
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=4
python3 -m unittest test_material_axis test_material_axis_eval
python3 material_axis.py check
python3 material_axis.py score
python3 material_axis_plots.py
```

For a new training run, use a fresh working copy with an empty `material_axis_results/` directory, PyTorch 2.8.0 with CUDA visible, `GPU_RATE` in USD/hour and `STOP_AT` as a Unix cutoff in seconds. Run `python3 material_axis.py train` followed by the CPU commands. A training cutoff does not release hardware. CPU replay with PyTorch 2.5.1 checks the selected validation MSE at all 50 leads before either test.

A and B have 44,246 and 50,827 windows respectively. Timestamp medians at lead 50 are 499.71 and 499.56 ms. We used recorded frame order without interpolation. Individual channel accuracy uses a predefined proxy because the [data archive](https://zenodo.org/records/17336134) and [dataset documentation](https://github.com/ARQ-CRISP/slip_detection_dataset_2025) did not identify a per-channel noise threshold. Skill is 100 × (1 − model MSE / persistence MSE) computed on each lead, with undefined denominators flagged. The 24 object/position cells in A correspond to 14 groups because both wooden surfaces share the ten held coordinates. These are overlapping windows on a previously examined dataset, so use the figures as exploratory results.
