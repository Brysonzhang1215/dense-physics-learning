#!/bin/bash
# Runs both native lengths with one architecture, on one device.
set -eu
: "${STOP_AT:?set an absolute UNIX deadline first}"
kind=$1
prefix=$2
shift 2
a=("${prefix}_A" "$kind" 50 25 "$@")
b=("${prefix}_B" "$kind" 30 10 "$@")
python -u debug_train.py "${a[@]}" --mode solo
python -u debug_train.py "${b[@]}" --mode solo
python -u debug_train.py "${a[@]}" --mode pair --partner "${prefix}_B" & p=$!
python -u debug_train.py "${b[@]}" --mode pair --partner "${prefix}_A"
wait "$p"
parallel=$(python - "$prefix" <<'PY'
import json,sys,torch
from pathlib import Path
def stat(k,mode):
    return json.loads((Path("debug_results")/(sys.argv[1]+"_"+k)/(mode+".json")).read_text())
pair=[stat(k,"pair") for k in 'AB']
speed=sum(r['windows_s'] for r in pair)
solo=max(stat(k,'solo')['windows_s'] for k in 'AB')
fits=sum(r['peak_bytes'] for r in pair)<torch.cuda.get_device_properties(0).total_memory*0.7
overlap=min(r['finished'] for r in pair)-max(r['started'] for r in pair)
print(int(fits and speed>solo and overlap>0))
PY
)
echo "Parallel fit: $parallel"
if [ "$parallel" = 1 ]; then
    python -u debug_train.py "${a[@]}" & p=$!
    python -u debug_train.py "${b[@]}"
    wait "$p"
else
    python -u debug_train.py "${a[@]}"
    python -u debug_train.py "${b[@]}"
fi
echo "PAIR COMPLETE $prefix"
