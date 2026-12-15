#!/usr/bin/env bash
set -euo pipefail
: "${STOP_AT:?Set a Unix timestamp cutoff}"
export OMP_NUM_THREADS=2
horizon=${HORIZON:-30}
case "$horizon" in
    30) root=axis_results ;;
    50) root=axis50_results ;;
    *) echo "Expected HORIZON=30 or 50" >&2; exit 1 ;;
esac
mkdir -p "$root"
run() {
    python -u axis_train.py "$1" --horizon "$horizon" --mode "$2" --seed "$3" "${@:4}" \
      >"$root/${1}_${3}_${2}.log" 2>&1
}
case "$1" in
    benchmark)
        python -m unittest -v test_axis_models
        python axis_train.py preflight --horizon "$horizon"
        run t1 solo 42
        run t3 solo 42
        run t1 pair 42 --partner t3_42 &
        a=$!
        run t3 pair 42 --partner t1_42 &
        b=$!
        status=0
        wait "$a" || status=$?
        wait "$b" || status=$?
        [ "$status" -eq 0 ] || exit "$status"
        echo BENCHMARKED
        ;;
    pair)
        for kind in t1 t3; do test -s "$root/${kind}_42/pair.json"; done
        run t1 fit 42 &
        a=$!
        run t3 fit 42 &
        b=$!
        status=0
        wait "$a" || status=$?
        wait "$b" || status=$?
        [ "$status" -eq 0 ] || exit "$status"
        echo FITTED
        ;;
    single)
        if [ ! -s "$root/${2}_${3}/solo.json" ]; then run "$2" solo "$3"; fi
        run "$2" fit "$3"
        echo FITTED
        ;;
    *) echo "Choose benchmark, pair, or single KIND SEED" >&2; exit 1 ;;
esac
