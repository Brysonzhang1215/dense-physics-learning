set -eu
python run.py A check
python run.py B check
python run.py A solo
python run.py B solo
python run.py A pair & p=$!
python run.py B pair
wait $p
cat results/?/sanity.json
