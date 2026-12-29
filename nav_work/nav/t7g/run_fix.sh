#!/bin/zsh
cd /Users/samsung-pc/MicroduckLab/nav_work/nav/t7g
PY=/Users/samsung-pc/MicroduckLab/.venvs/vision-sim/bin/python
export FIX=epi:mean:0.1 SUF=_g1 NET=Be7f DUMPN=0
(for t in t7t_l_s9 t7r_l_s8; do $PY trk_g.py $t aligned > logs/trk_g1_$t.log 2>&1; done) &
(for t in t7t_l_s8 t7r_l_s9; do $PY trk_g.py $t aligned > logs/trk_g1_$t.log 2>&1; done) &
wait
echo DONE > logs/fix.done
