#!/usr/bin/env bash
# One run with the width previously selected on 30-step validation.
set -eu
: "${STOP_AT:?Set STOP_AT to a Unix timestamp for the training deadline}"
export OMP_NUM_THREADS=2
root=debug_results/long50
width=$(python -c 'from long_eval import experiment; print(experiment(50)[1][0])')
mkdir "$root"
python -m unittest -v test_transformer >"$root/tests.log" 2>&1
python -u debug_train.py "long50/w$width" transformer 30 50 \
    --width "$width" --epochs 30 --seed 42 >"$root/w$width.log" 2>&1
python -u long_eval.py --horizon 50 >"$root/refit.log" 2>&1
echo DONE
