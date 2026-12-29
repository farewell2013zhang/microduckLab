#!/bin/zsh
# t13e/replay.sh: T13e offline tracker replay, Be7f vs Et13e3 (last.pt), tuning recordings t9b_l_s37/39/42,
# h2 = F1 (FIX touch=0.03) + A2 (APP llr py) + c3 (TRUST/ACQ/SHOLD), ORACLE none, TRUTH=v.
# Same env as t13a/rp13.sh + t13a/sweep4.sh "c3" (the replay that produced the c3 row of design §46a), only NET differs.
# trk_r13e.py / score_h13e.py / trust13.py = copies of t13a/trk_r13.py / score_h13.py / trust13.py with t13e paths + NET env.
# Sequential, ONE process at a time.
cd /Users/samsung-pc/MicroduckLab/nav_work/nav/t13e
PY=/Users/samsung-pc/MicroduckLab/.venvs/vision-sim/bin/python
E=(VPY_DIR=/Users/samsung-pc/MicroduckLab/nav_work/nav/t13a/vpy_t13a COAST_H=1 COAST_CONF=6 COAST_YOUNG=2 COAST_OFF=4 COAST_VDECAY=0.85 VPY_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1)
C3=(TRUST=ev:4:1:3:30 ACQ=gap:2:22:4:2 SHOLD=mem:150:0:1:0.5)
R=/Users/samsung-pc/MicroduckLab/nav_work/nav/t9/runs
for NET in Be7f Et13e3; do
  mkdir -p cache_$NET
  for T in t9b_l_s37 t9b_l_s39 t9b_l_s42; do
    free=$(df -g / | tail -1 | awk '{print $4}'); [ "$free" -lt 10 ] && { echo "disk low ($free GB), stop"; exit 1; }
    env $E $C3 NET=$NET NETCACHE=$PWD/cache_$NET FIX=epi:mean:0.1:touch=0.03 APP=llr:0.5:0.1:3:c APP_IMPL=py ORACLE=none $PY trk_r13e.py $T $R rp_c3_$NET > logs/trk_${T}_c3_$NET.log 2>&1 && SRC_RUNS=$R TRUTH=v $PY score_h13e.py $T rp_c3_$NET > logs/sc_${T}_c3_$NET.log 2>&1
    echo "$T $NET rc=$? $(date +%T)"
  done
done
$PY cmp_rp13e.py > res/replay_table.txt 2>&1; echo "cmp rc=$?"
echo REPLAY13E DONE
