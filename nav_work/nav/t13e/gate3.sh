#!/bin/zsh
# 1) gate the rule-picked Et13e2e2 (= Et13e2 ep2; no bias shift); 2) third variant Et13e3 = milder GEOX (p .3, a .15, b .3 deg) + AUGX, then val.
cd /Users/samsung-pc/MicroduckLab/nav_work/nav/t13e
PY=/Users/samsung-pc/MicroduckLab/.venvs/vision-sim/bin/python
TAGS=(t11b_l_s57 t11b_l_s58 t11b_l_s59 t11b_l_s60 t11b_l_s61 t11b_l_s62 t9b_l_s46 t9b_l_s48 t9b_l_s50 t13b_l_s1009)
N=Et13e3
TORCH_THREADS=4 $PY eval_pr.py $N $TAGS > logs/eval_$N.log 2>&1; $PY sum_pr.py Be7f Bt13a_b10 $N -- $TAGS > res/table_$N.txt 2>&1; cat res/table_$N.txt
$PY sim_eval13c.py $N seq held real photo_old photo_gen > logs/sim_$N.log 2>&1; tail -3 logs/sim_$N.log | cut -c1-300
echo "GATE1 DONE $(date +%T)"
echo GATE3 DONE
