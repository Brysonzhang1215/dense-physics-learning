set -eu
python -m unittest -v test_transformer
args=(attention transformer 30 10 --width 24 --epochs 30 --seed 42)
python -u debug_train.py "${args[@]}" --mode solo
python -u debug_train.py "${args[@]}" --mode fit
