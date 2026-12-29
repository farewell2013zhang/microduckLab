#!/bin/zsh
# t7q/run_q.sh SUF "ENV..." TAG...: trk_q.py + score_q.py (--draw if DRAW=1) + anal_q.py per TAG, sequentially.
cd /Users/samsung-pc/MicroduckLab/nav_work/nav/t7q
PY=/Users/samsung-pc/MicroduckLab/.venvs/vision-sim/bin/python
SUF=$1; EXTRA=$2; shift 2
for t in "$@"; do env ${=EXTRA} $PY trk_q.py $t $SUF > logs/trk${SUF}_$t.log 2>&1 && $PY score_q.py $t aligned_EQ$SUF ${DRAW:+--draw} > logs/sc_${t}$SUF.log 2>&1 && $PY anal_q.py $t aligned_EQ$SUF > logs/an_${t}$SUF.log 2>&1; done
echo DONE > logs/done$SUF
