#!/bin/zsh
# T7t3: generate 5100-5159, train Be7t3raw from Be7f (t7f + kept t7t scenes), calibrate on sim val -> Be7t3, evaluate.
PY=/Users/samsung-pc/MicroduckLab/.venvs/vision-sim/bin/python
N=/Users/samsung-pc/MicroduckLab/nav_work/nav; T=$N/t7t; L=$T/logs
$T/gen3.sh || exit 1
grep -q Traceback $L/gen3.log && { echo "gen FAILED"; exit 1; }
df -h / | tail -1
echo "train start $(date)"
cd $N/t7f
env INIT=Be7f POOL=3 EXTRA_DIRS=data/datagen_t7f:data/datagen_t7t MAX_LR=3e-4 $PY train_e7f.py Be7t3raw 6 > $L/train_Be7t3raw.log 2>&1 || { echo "train FAILED"; exit 1; }
echo "train done $(date)"
cd $T; $PY calib7t.py Be7f Be7t3raw Be7t3 > $L/calib_Be7t3.log 2>&1 || { echo "calib FAILED"; exit 1; }
$T/chain_eval.sh Be7t3
