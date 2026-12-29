#!/bin/zsh
# T7t chain (one heavy process at a time): train NAME from Be7f on old + t7f + t7t scenes, then net evals, then tracker h2 + score_h.
# usage: chain.sh NAME EPOCHS [extra env for training, e.g. "MAX_LR=3e-4"]
PY=/Users/samsung-pc/MicroduckLab/.venvs/vision-sim/bin/python
N=/Users/samsung-pc/MicroduckLab/nav_work/nav
T=$N/t7t; L=$T/logs
NAME=$1; EP=$2; EXTRA=${3:-}
df -h / | tail -1
echo "train start $(date)"
cd $N/t7f
env INIT=Be7f POOL=3 EXTRA_DIRS=data/datagen_t7f:data/datagen_t7t ${=EXTRA} $PY train_e7f.py $NAME $EP > $L/train_$NAME.log 2>&1 || { echo "train FAILED"; exit 1; }
echo "train done $(date)"; df -h / | tail -1
$PY $T/sim_eval7t.py $NAME seq held real photo_old photo_gen > $L/sim_$NAME.log 2>&1
for tg in t7r_l_s8 t7r_l_s9 t7t_l_s8 t7t_l_s9; do $PY $T/twin_eval7t.py $NAME $tg > $L/twin_${NAME}_$tg.log 2>&1; done
echo "net evals done $(date)"
cd $N/t7h
for tg in t7r_l_s8 t7r_l_s9 t7t_l_s8 t7t_l_s9; do
  env FIX=epi:mean:0.1 NET=$NAME SUF=_h2 COAST_H=1 COAST_CONF=6 COAST_YOUNG=2 COAST_OFF=4 COAST_VDECAY=0.85 $PY trk_h.py $tg aligned > $L/trk_${NAME}_$tg.log 2>&1 && $PY score_h.py $tg aligned_${NAME}_h2 > $L/sc_${NAME}_$tg.log 2>&1
done
echo "CHAIN DONE $(date)"
