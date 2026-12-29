#!/bin/bash
# dev variants, 2 at a time, after the cache build
cd /Users/samsung-pc/MicroduckLab/nav_work/nav/t48
PY=/Users/samsung-pc/MicroduckLab/.venvs/vision-sim/bin/python
rm -f logs/QV.DONE logs/QV.FAIL
while [ ! -f logs/QC.DONE ] && [ ! -f logs/QC.FAIL ]; do sleep 30; done
[ -f logs/QC.FAIL ] && { touch logs/QV.FAIL; exit 1; }
run2() { ( nice -n 19 $PY dev48.py $1 > logs/v_$1.log 2>&1 ) & P1=$!; ( nice -n 19 $PY dev48.py $2 > logs/v_$2.log 2>&1 ) & P2=$!; wait $P1; wait $P2; }
( nice -n 19 $PY dev48.py V0 > logs/v_V0.log 2>&1 ) & P1=$!
( nice -n 19 $PY dev48.py V1 TRAJ2=1 > logs/v_V1.log 2>&1 ) & P2=$!; wait $P1; wait $P2
( nice -n 19 $PY dev48.py V2 TRAJ2=1 TNONE=1 > logs/v_V2.log 2>&1 ) & P1=$!
( nice -n 19 $PY dev48.py V3 TRAJ2=1 TNONE=1 BIGZONE=1 > logs/v_V3.log 2>&1 ) & P2=$!; wait $P1; wait $P2
touch logs/QV.DONE
