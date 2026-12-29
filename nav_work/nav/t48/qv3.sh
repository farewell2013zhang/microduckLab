#!/bin/bash
cd /Users/samsung-pc/MicroduckLab/nav_work/nav/t48
PY=/Users/samsung-pc/MicroduckLab/.venvs/vision-sim/bin/python
rm -f logs/QV3.DONE
( nice -n 19 $PY dev48.py V6 TRAJ2=1 TNONE=1 OKN=6 > logs/v_V6.log 2>&1 ) & P1=$!
( nice -n 19 $PY dev48.py V7 TRAJ2=1 TNONE=1 OKN=8 > logs/v_V7.log 2>&1 ) & P2=$!; wait $P1; wait $P2
touch logs/QV3.DONE
