#!/usr/bin/env bash
# Run once per worker against the same filesystem and verified training array.
set -euo pipefail
: "${STOP_AT:?Unix cutoff in seconds}"
: "${GPU_RATE:?USD per GPU hour}"
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-2}
worker=${1:?worker name}
dir=video_results
mkdir -p "$dir/queue"
for job in video_42 t13_43 video_43 t13_44 video_44; do
    test "$(date +%s)" -lt "$STOP_AT"
    if ! mkdir "$dir/queue/$job" 2>/dev/null; then
        test -d "$dir/queue/$job" || exit 1
        continue
    fi
    echo "$worker $job $(date -u +%FT%TZ) start"
    python3 -u video_train.py "$job" > "$dir/$job.log" 2>&1
    grep -qx "COMPLETE $job" "$dir/$job.log"
    echo "$worker $job $(date -u +%FT%TZ) complete"
done
echo "$worker finished"
