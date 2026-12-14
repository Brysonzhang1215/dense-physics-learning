#!/usr/bin/env bash
# No test-based selection. Both experiments start from fresh parameters.
set -eu
: "${STOP_AT:?Set STOP_AT to a Unix timestamp for the training deadline}"
export OMP_NUM_THREADS=2
mkdir -p debug_results
mkdir debug_results/material
for h in 30 50; do
    python -u material.py "$h" >"debug_results/material/h$h.log" 2>&1
done
