#!/bin/bash
# t46 eval queue (detector frozen after the clip gate): detections s217/s218/s233 (2 processes), then post46 eval
cd /Users/samsung-pc/MicroduckLab/nav_work/nav/t46
PY=/Users/samsung-pc/MicroduckLab/.venvs/vision-sim/bin/python
L=logs; rm -f $L/Q46.DONE $L/Q46.FAIL
( nice -n 19 $PY run46.py t42v_l_s217 > $L/s217.log 2>&1 && nice -n 19 $PY run46.py t42v_l_s233 > $L/s233.log 2>&1 ) &
P1=$!
( nice -n 19 $PY run46.py t42v_l_s218 > $L/s218.log 2>&1 ) &
P2=$!
wait $P1; A=$?; wait $P2; B=$?
if [ $A -eq 0 ] && [ $B -eq 0 ] && PERS=3 nice -n 19 $PY post46.py eval > $L/post_eval.log 2>&1; then touch $L/Q46.DONE; else touch $L/Q46.FAIL; fi
