#!/usr/bin/env bash
# Start once per GPU with the same working directory and a distinct worker ID.
# Workers share the immutable data and reserve each run with an atomic mkdir.
set -euo pipefail
: "${STOP_AT:?set a shared Unix cutoff}" "${GPU_RATE:?set the actual hourly rate}"
export HORIZON=50 OMP_NUM_THREADS=2
worker=${1:?worker name required}
out=axis50_results
queue="$out/queue"
mkdir -p "$queue"
test -s "$out/preflight_cuda.json"
jobs=(t1_42 t3_42 transformer_42 shared_42 t1_43 t3_43 transformer_43
      t1_44 t3_44 transformer_44 t13_42 t2_42 t13_43 t2_43 t13_44 t2_44
      t4_42 t4_43 t4_44 t5_42 t5_43 t5_44)
for job in "${jobs[@]}"; do
    test "$(date +%s)" -lt "$STOP_AT"
    if ! mkdir "$queue/$job" 2>/dev/null; then
        test -d "$queue/$job" || exit 1
        continue
    fi
    echo "$worker $job $(date -u +%FT%TZ) start"
    test ! -e "$out/$job/curve.jsonl"
    bash axis_phase.sh single "${job%_*}" "${job#*_}"
    grep -qx "COMPLETE $job" "$out/${job}_fit.log"
    echo "$worker $job $(date -u +%FT%TZ) complete"
done
echo "$worker finished"
