#!/bin/zsh
cd /Users/samsung-pc/MicroduckLab/nav_work/nav/t7g
PY=/Users/samsung-pc/MicroduckLab/.venvs/vision-sim/bin/python
(for t in t7r_l_s8 t7t_l_s8; do SUF=_g0 NET=Be7f $PY trk_g.py $t aligned > logs/trk_g0_$t.log 2>&1; done) &
(for t in t7t_l_s9 t7r_l_s9; do SUF=_g0 NET=Be7f $PY trk_g.py $t aligned > logs/trk_g0_$t.log 2>&1; done) &
wait
echo DONE > logs/base.done
