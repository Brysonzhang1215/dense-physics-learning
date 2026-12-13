#!/bin/bash
# Independent full-data screens. Epoch limit is fixed before each launch.
set -eu
: "${STOP_AT:?provide a training deadline}"
run() {
    echo "screen $*"
    python -u debug_train.py "$@" --epochs 20
}
case "$1" in
  sizes)
    run small shared 30 10 --width 16
    run large shared 30 10 --width 128
    ;;
  lengths)
    run short shared 10 10 --width 64
    run long shared 50 10 --width 64
    run near shared 30 5 --width 64
    ;;
  controls)
    run alternate shared 30 10 --width 64 --alt
    run linear linear 30 10
    ;;
  repeats)
    run repeat43 shared 30 10 --width 64 --seed 43 --trace
    run repeat44 shared 30 10 --width 64 --seed 44 --trace
    ;;
  *) exit 2;;
esac
echo "SCREEN COMPLETE $1"
