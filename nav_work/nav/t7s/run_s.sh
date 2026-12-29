#!/bin/zsh
# t7s/run_s.sh SUF "ENV..." TAG...: trk_s.py (h2 coast env always, VPY_DIR from ENV or t7s build) + score_s.py (--draw if DRAW=1);
# PRIO=bg runs on E-cores (taskpolicy -c background) for timing.
cd /Users/samsung-pc/MicroduckLab/nav_work/nav/t7s
PY=/Users/samsung-pc/MicroduckLab/.venvs/vision-sim/bin/python
SUF=$1; EXTRA=$2; shift 2
TP=(); [[ $PRIO == bg ]] && TP=(taskpolicy -c background)
for t in "$@"; do
  env COAST_H=1 COAST_CONF=6 COAST_YOUNG=2 COAST_OFF=4 COAST_VDECAY=0.85 VPY_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 ${=EXTRA} $TP $PY trk_s.py $t $SUF > logs/trk${SUF}_$t.log 2>&1 || continue
  $PY score_s.py $t aligned_H$SUF ${DRAW:+--draw} > logs/sc_${t}$SUF.log 2>&1
done
echo DONE > logs/done$SUF
