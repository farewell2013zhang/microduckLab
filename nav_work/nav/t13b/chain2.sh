#!/bin/zsh
# After Bt13a's sim eval: stop post_chain (its Bt13a replays), run sim eval + replays for the chosen operating point Bt13a_b10.
cd /Users/samsung-pc/MicroduckLab/nav_work/nav/t13b
until grep -q "sim done" chain_Bt13a.out; do sleep 5; done
pkill -f "post_chain.sh Bt13a"; sleep 1; pkill -f "trk_r13b.py"; sleep 2
rm -f out/*rp_Bt13a.jsonl
PY=/Users/samsung-pc/MicroduckLab/.venvs/vision-sim/bin/python
E=(COAST_H=1 COAST_CONF=6 COAST_YOUNG=2 COAST_OFF=4 COAST_VDECAY=0.85 VPY_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 FAST_FIX=2 FAST_NET=1)
R=/Users/samsung-pc/MicroduckLab/nav_work/nav/t9/runs; NET=Bt13a_b10
for T in t9b_l_s37 t9b_l_s39 t9b_l_s42; do
  env $E NET=$NET FIX=epi:mean:0.1:touch=0.03 APP=llr:0.5:0.1:3:c APP_IMPL=py ORACLE=none $PY trk_r13b.py $T $R rp_$NET > logs/trk_${T}_$NET.log 2>&1 && SRC_RUNS=$R TRUTH=v $PY score_h13b.py $T rp_$NET > logs/sc_${T}_$NET.log 2>&1
  echo "$T replay rc $? $(date +%T)"
done
$PY ../t7t/sim_eval7t.py $NET seq held real photo_old photo_gen > logs/sim_$NET.log 2>&1; echo "sim b10 done rc $? $(date)"
echo CHAIN2 DONE
