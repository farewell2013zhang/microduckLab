#!/bin/zsh
# t15/run15c.sh: T15 STEPFIX SF_MAXDEG=0.6 on the LOGGED step (no REALSTEP), Be7f.
# Starts after RUN15A DONE. ONE process.
cd /Users/samsung-pc/MicroduckLab/nav_work/nav/t15
PY=/Users/samsung-pc/MicroduckLab/.venvs/vision-sim/bin/python
E=(VPY_DIR=/Users/samsung-pc/MicroduckLab/nav_work/nav/t13a/vpy_t13a COAST_H=1 COAST_CONF=6 COAST_YOUNG=2 COAST_OFF=4 COAST_VDECAY=0.85 VPY_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1)
C3=(TRUST=ev:4:1:3:30 ACQ=gap:2:22:4:2 SHOLD=mem:150:0:1:0.5)
R=/Users/samsung-pc/MicroduckLab/nav_work/nav/t9/runs; NET=Be7f
for V in sfm; do
  if [ $V = rsT ]; then CD=$PWD/cache_rs_$NET; X=(REALSTEP=real STEPFIX=1 SF_USE=trk); else CD=$PWD/cache_sfm_$NET; X=(STEPFIX=1 SF_MAXDEG=0.6); mkdir -p $CD; fi
  for T in t9b_l_s37 t9b_l_s39 t9b_l_s42; do
    free=$(df -g / | tail -1 | awk '{print $4}'); [ "$free" -lt 10 ] && { echo "disk low ($free GB), stop"; exit 1; }
    env $E $C3 $X NET=$NET NETCACHE=$CD FIX=epi:mean:0.1:touch=0.03 APP=llr:0.5:0.1:3:c APP_IMPL=py ORACLE=none $PY trk_r15.py $T $R rp_${V}_$NET > logs/trk_${T}_${V}_$NET.log 2>&1 && SRC_RUNS=$R TRUTH=v $PY score_h15.py $T rp_${V}_$NET > logs/sc_${T}_${V}_$NET.log 2>&1
    rc=$?; [ $V = sfm ] && $PY blobs15.py $CD $T 2 > logs/bl_${T}_${V}_$NET.log 2>&1
    echo "$T $V $NET rc=$rc $(date +%T)"
  done
done
echo RUN15C DONE
