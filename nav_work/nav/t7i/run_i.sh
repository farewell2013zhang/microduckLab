#!/bin/zsh
# t7i/run_i.sh SUF "ENV..." TAG...: runs trk_i.py (Be7f, FIX=epi:mean:0.1, T7h baseline h2 coast env) on each TAG sequentially
# with the extra env, then score_i.py.
cd /Users/samsung-pc/MicroduckLab/nav_work/nav/t7i
PY=/Users/samsung-pc/MicroduckLab/.venvs/vision-sim/bin/python
SUF=$1; EXTRA=$2; shift 2
for t in "$@"; do env FIX=epi:mean:0.1 NET=Be7f SUF=$SUF COAST_H=1 COAST_CONF=6 COAST_YOUNG=2 COAST_OFF=4 COAST_VDECAY=0.85 ${=EXTRA} $PY trk_i.py $t aligned > logs/trk${SUF}_$t.log 2>&1 && $PY score_i.py $t aligned_Be7f$SUF > logs/sc_${t}$SUF.log 2>&1; done
echo DONE > logs/done$SUF
