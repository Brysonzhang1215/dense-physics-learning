#!/usr/bin/env bash
# Run two Transformer widths concurrently. Only the validation winner is refitted.
set -eu
: "${STOP_AT:?Set STOP_AT to a Unix timestamp for the training deadline}"
export OMP_NUM_THREADS=2
root=debug_results/long30
mkdir -p debug_results
mkdir "$root"
python -m unittest -v test_transformer >"$root/tests.log" 2>&1
train_width() {
    python -u debug_train.py "long30/w$1" transformer 30 30 \
        --width "$1" --epochs 30 --seed 42 >"$root/w$1.log" 2>&1
}
train_width 24 &
small=$!
train_width 48 &
large=$!
status=0
wait "$small" || status=$?
wait "$large" || status=$?
if [ "$status" -ne 0 ]; then exit "$status"; fi
python -u long_eval.py >"$root/refit.log" 2>&1
echo "DONE"
