#!/bin/bash
# t46 detection queue: clips, then eval detections (2 processes)
cd /Users/samsung-pc/MicroduckLab/nav_work/nav/t46
PY=/Users/samsung-pc/MicroduckLab/.venvs/vision-sim/bin/python
L=logs; rm -f $L/Q46A.DONE $L/Q46A.FAIL
( nice -n 19 $PY run46.py t42v_l_s218 clips > $L/clips.log 2>&1 && nice -n 19 $PY run46.py t42v_l_s217 > $L/s217.log 2>&1 ) &
P1=$!
( nice -n 19 $PY run46.py t42v_l_s218 > $L/s218.log 2>&1 && nice -n 19 $PY run46.py t42v_l_s233 > $L/s233.log 2>&1 ) &
P2=$!
wait $P1; A=$?; wait $P2; B=$?
if [ $A -eq 0 ] && [ $B -eq 0 ]; then touch $L/Q46A.DONE; else touch $L/Q46A.FAIL; fi
