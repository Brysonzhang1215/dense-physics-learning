#!/usr/bin/env bash
# Execute from the repository root on a Runpod CUDA pod with mounted storage.
set -euo pipefail
: "${RUNPOD_POD_ID:?Runpod required}"
: "${STOP_AT:?Set the approved Unix cutoff}"
export OMP_NUM_THREADS=2 PYTHONUNBUFFERED=1
mkdir -p data grasp_results
if ! test -s data/raw.npy || ! test -s results/manifest.json; then
    if ! python3 -c 'import h5py' >/dev/null 2>&1; then python3 -m pip install -q h5py; fi
    if ! test -s data/raw.zip; then
        curl --fail --location --silent --show-error --retry 3 https://zenodo.org/records/17336134/files/Lets_Dense_2025_h5py_files.zip -o data/download.zip
        mv data/download.zip data/raw.zip
    fi
    python3 audit.py >audit.log
fi
python3 video_train.py check >grasp_results/preflight.json
python3 -m unittest -v test_transfer_channel test_grasp_context >grasp_results/tests.log 2>&1
sha256sum data/raw.npy results/manifest.json >>grasp_results/tests.log
python3 grasp_study.py train --arms baseline context loss combined >grasp_results/train.log 2>&1
python3 grasp_study.py score --arms baseline context loss combined >grasp_results/score.log 2>&1
(
    cd grasp_results
    find . -type f ! -name checksums.sha256 -print0 | sort -z | xargs -0 sha256sum >checksums.sha256
)
