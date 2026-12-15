# Reproduce the 30→50 joint tactile comparison

Use the original [data preparation](../RUNS.md) to rebuild the two arrays in `data/`. The manifest and original T1 + T3 checkpoint are tracked. Use the [frozen protocol](plan.md) and [example IDs](examples.json). The selection script reads the four previous examples’ identifiers and recomputes the history-only selection from the original readings. It checks the committed list rather than replacing it when the file exists.

## Replay on CPU

Run from the project root with PyTorch, NumPy and Matplotlib. The reference replay uses PyTorch 2.5.1 on CPU. No GPU is required for the analysis. The last three commands rebuild the reports and figures from the saved tables, JSON and training histories. Check the downloaded artifacts from the repository root with `shasum -a 256 -c video_results/artifacts.sha256` before regenerating any files.

```bash
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=4
python3 -m unittest discover -p 'test_video*.py'
python3 video_train.py check
python3 video_examples.py
python3 video_score.py persistence t13_42 video_42 t13_43 video_43 t13_44 video_44
python3 video_compare.py
python3 video_plots.py
python3 video_report.py
python3 video_learning.py
```

For an independent check, run `python3 video_verify.py` after rebuilding. It recomputes all reported metrics from the saved error sums, checks the paired trajectories and gallery PNGs, and replays persistence from the raw arrays when both are present.

Every selected checkpoint must have matching split, hyperparameters, training-only channel statistics, and a complete training history. CPU inference must also reproduce all 50 validation MSEs within relative tolerance 0.0002 before scoring. The original checkpoint has an additional SHA-256 check. The scorer selects the same model for both reports and records both accuracy thresholds in a single pass. Trial sums, window counts and lead scores are cross-checked before generating tables.

## New training

Start in a separate working copy with all five new job directories absent and an empty `video_results/queue`. Keep `material_axis_results/`, the frozen examples and the audited data. The original seed-42 T1 + T3 is reused. All training uses AdamW with learning rate 0.001, weight decay 0.0001 and gradient norm cap 1. Each epoch comprises 1,244 updates, 1,243 batches of 256 and a final 95 windows. Use a fresh shell with CUDA visible for GPU training. On an Apple GPU, set `VIDEO_MPS=1` instead. The MPS path keeps data, shuffling, loss and high-precision statistics on CPU while placing the network and optimiser on the GPU. The same code also supports CPU training.

```bash
# Example cutoff for a local run. Change it to suit your actual time budget.
export STOP_AT=$(( $(date +%s) + 86400 ))
export GPU_RATE=0
bash video_suite.sh worker1
```

On rented hardware set `GPU_RATE` to the actual hourly rate and choose a cutoff consistent with your budget. The script checks the Unix cutoff in seconds. It does not release rented resources. An optional second worker on a separate GPU sharing the filesystem uses `bash video_suite.sh worker2`. Jobs are reserved with an atomic directory creation. A single new fit can be run with `python3 video_train.py video_42`. After fitting, use the CPU replay above.
