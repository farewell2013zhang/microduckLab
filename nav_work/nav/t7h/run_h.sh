#!/bin/zsh
# t7h/run_h.sh SUF "ENV..." TAG...: runs trk_h.py (Be7f, FIX=epi:mean:0.1) on each TAG sequentially with the extra env.
cd /Users/samsung-pc/MicroduckLab/nav_work/nav/t7h
PY=/Users/samsung-pc/MicroduckLab/.venvs/vision-sim/bin/python
SUF=$1; EXTRA=$2; shift 2
for t in "$@"; do env FIX=epi:mean:0.1 NET=Be7f SUF=$SUF ${=EXTRA} $PY trk_h.py $t aligned > logs/trk${SUF}_$t.log 2>&1 && $PY score_h.py $t aligned_Be7f$SUF > logs/sc_${t}$SUF.log 2>&1; done
echo DONE > logs/done$SUF
