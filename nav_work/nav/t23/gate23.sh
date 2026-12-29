#!/bin/zsh
# t23/gate23.sh NAME START: T13e gates for a T23 net (twin held-out recurrent eval_pr23 + sim recurrent sim_eval23), table res/gate_NAME.txt.
cd /Users/samsung-pc/MicroduckLab/nav_work/nav/t23
PY=/Users/samsung-pc/MicroduckLab/.venvs/vision-sim/bin/python
df -h ~ | tail -1
TAGS=(t11b_l_s57 t11b_l_s58 t11b_l_s59 t11b_l_s60 t11b_l_s61 t11b_l_s62 t9b_l_s46 t9b_l_s48 t9b_l_s50 t13b_l_s1009)
TORCH_THREADS=${TT:-2} $PY sim_eval23.py $1 seq held real photo_old photo_gen > logs/sim_$1.log 2>&1 || echo "sim fail"
TORCH_THREADS=${TT:-2} $PY eval_pr23.py $1 $TAGS > logs/eval_$1.log 2>&1 || echo "eval fail"
$PY gate_tab23.py $1 $2 > res/gate_$1.txt 2>&1; cat res/gate_$1.txt
echo GATE23 $1 DONE
