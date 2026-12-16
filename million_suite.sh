#!/usr/bin/env bash
# Run from a checkout with the verified public readings and split manifest.
set -euo pipefail
: "${RUNPOD_POD_ID:?Runpod required}"
: "${STOP_AT:?Approved Unix training cutoff required}"
export OMP_NUM_THREADS=2 PYTHONUNBUFFERED=1
mkdir -p million_results
python3 -m unittest -v test_transfer_channel test_grasp_context test_width test_million > million_results/tests.log 2>&1
sha256sum data/raw.npy results/manifest.json >> million_results/tests.log
python3 million_study.py train > million_results/train.log 2>&1
python3 million_study.py score > million_results/score.log 2>&1
(
  cd million_results
  find . -type f ! -name checksums.sha256 -print0 | sort -z | xargs -0 sha256sum >checksums.sha256
)
