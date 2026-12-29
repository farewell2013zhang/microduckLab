#!/bin/zsh
# t7f chain: wait for the 4000-4089 scenes, train Be7f (CPU), then evaluate as t7n (2 streams at most)
PY=/Users/samsung-pc/MicroduckLab/.venvs/vision-sim/bin/python
T=/Users/samsung-pc/MicroduckLab/nav_work/nav/t7f
until [ -f $T/logs/gen.done ]; do sleep 600; done
df -h / | tail -1
cd $T
echo "train start $(date)"
INIT=Bb POOL=3 $PY train_e7f.py Be7f 8 > $T/logs/train_Be7f.log 2>&1 || { echo "train FAILED"; exit 1; }
echo "train done $(date)"
df -h / | tail -1
($PY sim_eval7f.py Be7f seq held real photo_old photo_gen > logs/sim_Be7f.log 2>&1) &
(for tg in t7r_l_s8 t7r_l_s9 t7t_l_s8 t7t_l_s9; do $PY twin_eval7f.py Be7f $tg > logs/twin_Be7f_$tg.log 2>&1; done) &
wait
echo "net evals done $(date)"
(for tg in t7r_l_s8 t7r_l_s9; do NET=Be7f $PY trk_n7f.py $tg aligned > logs/trk_Be7f_$tg.log 2>&1; $PY ../t7/score.py $tg aligned_Be7f > logs/score_Be7f_$tg.log 2>&1; done) &
(for tg in t7t_l_s8 t7t_l_s9; do NET=Be7f $PY trk_n7f.py $tg aligned > logs/trk_Be7f_$tg.log 2>&1; $PY ../t7/score.py $tg aligned_Be7f > logs/score_Be7f_$tg.log 2>&1; done) &
wait
echo "CHAIN DONE $(date)"
