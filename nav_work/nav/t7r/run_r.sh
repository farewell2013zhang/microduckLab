#!/bin/zsh
# t7r/run_r.sh SUF "ENV..." TAG...: trk_r.py (h2 coast env always) + score_r.py on the FU stream (--draw if DRAW=1) and,
# if BOTH=1, on the net tracker's (H) and EQ's (E) own streams; sequential per TAG.
cd /Users/samsung-pc/MicroduckLab/nav_work/nav/t7r
PY=/Users/samsung-pc/MicroduckLab/.venvs/vision-sim/bin/python
SUF=$1; EXTRA=$2; shift 2
for t in "$@"; do
  env COAST_H=1 COAST_CONF=6 COAST_YOUNG=2 COAST_OFF=4 COAST_VDECAY=0.85 ${=EXTRA} $PY trk_r.py $t $SUF > logs/trk${SUF}_$t.log 2>&1 || continue
  $PY score_r.py $t aligned_FU$SUF ${DRAW:+--draw} > logs/sc_FU_${t}$SUF.log 2>&1
  if [[ -n $BOTH ]]; then
    $PY score_r.py $t aligned_H$SUF > logs/sc_H_${t}$SUF.log 2>&1
    $PY score_r.py $t aligned_E$SUF > logs/sc_E_${t}$SUF.log 2>&1
  fi
done
echo DONE > logs/done$SUF
