#!/bin/zsh
# t40/rp40.sh SUF "ENV" "TAGS" [score]: t28/trk_r28.py replay with the c3m3 env of t28/rp28.sh + ENV; rows to t40/out (OUTD); score=1 ->
# rows also scored (TRUTH v19 -> t28 score_h28 into t28/sc via TRK_DIR=t40/out) and v38 rescore (t39/rescore39.py).
cd /Users/samsung-pc/MicroduckLab/nav_work/nav/t28
PY=/Users/samsung-pc/MicroduckLab/.venvs/vision-sim/bin/python
N=/Users/samsung-pc/MicroduckLab/nav_work/nav
E=(VPY_DIR=$N/t19/vpy_t19 COAST_H=1 COAST_CONF=6 COAST_YOUNG=2 COAST_OFF=4 COAST_VDECAY=0.85 VPY_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 REALSTEP=real TRUST=ev:4:1:3:30 ACQ=gap:2:22:4:2 SHOLD=mem:150:0:1:0.5 MEARN=1 MFAIL=1 MUNK=1)
R=$N/t9/runs; S=$1; X=(${=2})
for T in ${=3}; do
  free=$(df -g /System/Volumes/Data | tail -1 | awk '{print $4}'); [ "$free" -lt 8 ] && { echo "disk low ($free GB), stop"; exit 1; }
  case $T in t9n*) NC=$N/t39/cache;; *) NC=$N/t19/cache_real;; esac
  if [ ! -f $N/t40/out/$T.trk_rp_$S.jsonl ] || [ ! -f $N/t40/logs/trk_${T}_$S.ok ]; then
    env $E NETCACHE=$NC OUTD=$N/t40/out $X FEAT=0 FIX=epi:mean:0.1:touch=0.03 APP=llr:0.5:0.1:3:c APP_IMPL=py $PY trk_r28.py $T $R rp_$S > $N/t40/logs/trk_${T}_$S.log 2>&1 || { echo "FAIL trk $T $S"; exit 2; }
    touch $N/t40/logs/trk_${T}_$S.ok
  fi
  if [ "$4" = "1" ] && [ ! -f $N/t28/sc/frames_${T}_rp_${S}_v38.npz ]; then
    (cd $N/t19/truth && SRC_RUNS=$R TRK_DIR=$N/t40/out TRUTH=v19 $PY $N/t28/score_h28.py $T rp_$S > $N/t40/logs/sc_${T}_$S.log 2>&1) || { echo "FAIL score $T $S"; exit 2; }
    $PY $N/t39/rescore39.py t28/sc $S $T >> $N/t40/logs/rescore.log 2>&1 || { echo "FAIL rescore $T $S"; exit 2; }
  fi
  echo "$T $S done $(date +%T)"
done
echo RP40 $S DONE
