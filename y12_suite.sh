#!/usr/bin/env bash
# Run only on the temporary training GPU, with the mounted workspace as cwd.
set -euo pipefail
: "${RUNPOD_POD_ID:?Runpod required}"
: "${STOP_AT:?Approved Unix training cutoff required}"
export OMP_NUM_THREADS=2 PYTHONUNBUFFERED=1
mkdir -p y12_results
python3 -m unittest -v test_transfer_channel test_grasp_context test_twenty test_y12 > y12_results/tests.log 2>&1
sha256sum data/raw.npy results/manifest.json >> y12_results/tests.log
python3 y12_study.py train > y12_results/train.log 2>&1
sha256sum twenty_results/scale_{42,43,44}/selected.npz >> y12_results/tests.log
python3 y12_study.py score > y12_results/score.log 2>&1
(
  cd y12_results
  find . -type f ! -name checksums.sha256 -print0 | sort -z | xargs -0 sha256sum >checksums.sha256
)
