#!/bin/zsh
# 1) gate the rule-picked Et13e2e2 (= Et13e2 ep2; no bias shift); 2) third variant Et13e3 = milder GEOX (p .3, a .15, b .3 deg) + AUGX, then val.
cd /Users/samsung-pc/MicroduckLab/nav_work/nav/t13e
PY=/Users/samsung-pc/MicroduckLab/.venvs/vision-sim/bin/python
TAGS=(t11b_l_s57 t11b_l_s58 t11b_l_s59 t11b_l_s60 t11b_l_s61 t11b_l_s62 t9b_l_s46 t9b_l_s48 t9b_l_s50 t13b_l_s1009)
N=Et13e2e2
TORCH_THREADS=4 $PY eval_pr.py $N $TAGS > logs/eval_$N.log 2>&1; $PY sum_pr.py Be7f Bt13a_b10 $N -- $TAGS > res/table_$N.txt 2>&1; cat res/table_$N.txt
$PY sim_eval13c.py $N seq held real photo_old photo_gen > logs/sim_$N.log 2>&1; tail -3 logs/sim_$N.log | cut -c1-300
echo "GATE1 DONE $(date +%T)"
B=(INIT=Be7f DEV=mps POOL=4 TORCH_THREADS=2 EXTRA_DIRS=data/datagen_t7f:data/datagen_t7t:data/datagen_t13c OLD_PER_EPOCH=45 GEN_PER_EPOCH=90 TWIN_DIRS=data/no_twin TWIN_STEP=2 MAX_LR=2e-4 KD_W=1)
env $B GEOX=1 AUGX=1 GEO_P=.3 GEO_A=.15 GEO_N=.3 $PY train_t13e.py Et13e3 4 > logs/train_Et13e3.log 2>&1; echo "e3 rc $? $(date +%T)"
TWIN_VAL=data/twin_t13c_val $PY val_13e.py Et13e3:ep2 Et13e3 > logs/val_e3.log 2>&1; cat logs/val_e3.log
df -h ~ | tail -1
echo GE3 DONE
