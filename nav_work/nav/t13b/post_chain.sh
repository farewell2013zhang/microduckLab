#!/bin/zsh
# T13b after training: per-frame eval (10 held-out twin recordings), sim/photo generality eval, tracker replay on 3 tuning recordings.
NET=${1:-Bt13a}
cd /Users/samsung-pc/MicroduckLab/nav_work/nav/t13b
PY=/Users/samsung-pc/MicroduckLab/.venvs/vision-sim/bin/python
TAGS="t11b_l_s57 t11b_l_s58 t11b_l_s59 t11b_l_s60 t11b_l_s61 t11b_l_s62 t9b_l_s46 t9b_l_s48 t9b_l_s50 t13b_l_s1009"
TORCH_THREADS=4 $PY eval_pr.py $NET ${=TAGS} > logs/eval_$NET.log 2>&1
$PY sum_pr.py Be7f $NET -- ${=TAGS} > res/table_$NET.txt 2>&1; cat res/table_$NET.txt
echo "pr done $(date)"
$PY ../t7t/sim_eval7t.py $NET seq held real photo_old photo_gen > logs/sim_$NET.log 2>&1; echo "sim done rc $? $(date)"
E=(COAST_H=1 COAST_CONF=6 COAST_YOUNG=2 COAST_OFF=4 COAST_VDECAY=0.85 VPY_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 FAST_FIX=2 FAST_NET=1)
R=/Users/samsung-pc/MicroduckLab/nav_work/nav/t9/runs
for T in t9b_l_s37 t9b_l_s39 t9b_l_s42; do
  env $E NET=$NET FIX=epi:mean:0.1:touch=0.03 APP=llr:0.5:0.1:3:c APP_IMPL=py ORACLE=none $PY trk_r13b.py $T $R rp_$NET > logs/trk_${T}_$NET.log 2>&1 && SRC_RUNS=$R TRUTH=v $PY score_h13b.py $T rp_$NET > logs/sc_${T}_$NET.log 2>&1
  echo "$T replay rc $? $(date +%T)"
done
echo CHAIN DONE
