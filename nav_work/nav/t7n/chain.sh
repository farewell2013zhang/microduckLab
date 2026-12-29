#!/bin/zsh
# T7n chain (main session): wait for data + Bb photo eval, then train Bg7n, then evaluate old vs new
PY=/Users/samsung-pc/MicroduckLab/.venvs/vision-sim/bin/python
T=/Users/samsung-pc/MicroduckLab/nav_work/nav/t7n
until grep -q "c2 done" $T/cap_gen.log 2>/dev/null && ! pgrep -f "Python sim_eval.py Bb" >/dev/null; do sleep 600; done
df -h / | tail -1
cd /Users/samsung-pc/MicroduckLab/vision-sim
echo "train start $(date)"
INIT=Bb AUG2=1 EXTRA_DIRS=data/datagen_gen $PY train_general.py Bg7n 8 > $T/train_Bg7n.log 2>&1 || { echo "train FAILED"; exit 1; }
echo "train done $(date)"
cd $T
$PY sim_eval.py Bg7n seq held real photo_old photo_gen > sim_Bg7n.log 2>&1
for tg in t7r_l_s8 t7r_l_s9 t7t_l_s8 t7t_l_s9; do $PY twin_eval.py Bg7n $tg > twin_Bg7n_$tg.log 2>&1; done
for tg in t7r_l_s8 t7r_l_s9 t7t_l_s8 t7t_l_s9; do NET=Bg7n $PY trk_n.py $tg aligned > trk_Bg7n_$tg.log 2>&1; $PY ../t7/score.py $tg aligned_Bg7n > score_Bg7n_$tg.log 2>&1; done
$PY draw_examples.py Bb Bg7n > draw.log 2>&1
echo "CHAIN DONE $(date)"
