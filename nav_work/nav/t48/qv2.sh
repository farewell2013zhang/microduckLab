#!/bin/bash
cd /Users/samsung-pc/MicroduckLab/nav_work/nav/t48
PY=/Users/samsung-pc/MicroduckLab/.venvs/vision-sim/bin/python
rm -f logs/QV2.DONE
( nice -n 19 $PY dev48.py V4 TRAJ2=1 TNONE=1 BIGZONE=1 OKN=4 > logs/v_V4.log 2>&1 ) & P1=$!
( nice -n 19 $PY dev48.py V5 TRAJ2=1 TNONE=1 BIGZONE=1 OKN=6 > logs/v_V5.log 2>&1 ) & P2=$!; wait $P1; wait $P2
touch logs/QV2.DONE
