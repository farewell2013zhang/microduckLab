#!/bin/zsh
# t27/rpol27.sh SEED: open-loop replay on the BASE online recording t27b_l_sSEED (t27/runs) with t27/trk_r27.py, logged robot-side steps
# (no REALSTEP), same h2 c3 env as rp27.sh; fresh net cache t27/olcache built by the off arm (olb), reused by m3 (olm); scored TRUTH=v19 by
# score_ol27.py (t27/truth) -> t27/ol/sc.
cd /Users/samsung-pc/MicroduckLab/nav_work/nav/t27
PY=/Users/samsung-pc/MicroduckLab/.venvs/vision-sim/bin/python
N=/Users/samsung-pc/MicroduckLab/nav_work/nav
E=(VPY_DIR=$N/t19/vpy_t19 COAST_H=1 COAST_CONF=6 COAST_YOUNG=2 COAST_OFF=4 COAST_VDECAY=0.85 VPY_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 TRUST=ev:4:1:3:30 ACQ=gap:2:22:4:2 SHOLD=mem:150:0:1:0.5 NETCACHE=$N/t27/olcache OUTD=$N/t27/ol/out FEAT=0 FIX=epi:mean:0.1:touch=0.03 APP=llr:0.5:0.1:3:c APP_IMPL=py)
T=t27b_l_s$1
for A in olb olm; do
  free=$(df -g /System/Volumes/Data | tail -1 | awk '{print $4}'); [ "$free" -lt 8 ] && { echo "disk low ($free GB), stop"; exit 1; }
  X=(); [ $A = olm ] && X=(MEARN=1 MFAIL=1 MUNK=1)
  [ -f ol/sc/out/$T.score_rp_${A}_v19_h.json ] && continue
  env $E $X $PY trk_r27.py $T $N/t27/runs rp_$A > logs/ol_${T}_$A.log 2>&1 \
    && TRUTH=v19 $PY score_ol27.py $T rp_$A > logs/olsc_${T}_$A.log 2>&1
  rc=$?; echo "$T $A done $(date +%T) rc=$rc"; [ $rc -ne 0 ] && exit 2
done
exit 0
