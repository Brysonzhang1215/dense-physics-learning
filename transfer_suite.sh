#!/usr/bin/env bash
set -euo pipefail
: "${STOP_AT:?Unix cutoff time}"
: "${RUNPOD_POD_ID:?Use a Runpod GPU}"
export OMP_NUM_THREADS=2
mkdir -p data
if ! python3 -c 'import h5py' >/dev/null 2>&1; then python3 -m pip install -q h5py; fi
if ! test -s data/raw.zip; then
    curl --fail --location --silent --show-error --retry 3 https://zenodo.org/records/17336134/files/Lets_Dense_2025_h5py_files.zip -o data/download.zip
    mv data/download.zip data/raw.zip
fi
python3 audit.py > audit.log
python3 video_train.py check > preflight.json
python3 -m unittest -v test_transfer_channel > tests.log 2>&1
sha256sum data/raw.npy data/ms.npy results/manifest.json >> tests.log
python3 -u transfer_train.py patch channel depth robust
