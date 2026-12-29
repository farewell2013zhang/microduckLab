#!/bin/bash
# t47 frozen eval queue: 2 workers (chunks interleaved), then post47 (table, worst-case PNGs, Fc deletion handled by hand)
cd /Users/samsung-pc/MicroduckLab/nav_work/nav/t47
PY=/Users/samsung-pc/MicroduckLab/.venvs/vision-sim/bin/python
L=logs; rm -f $L/Q47.DONE $L/Q47.FAIL
( nice -n 19 $PY eval47.py run 0 > $L/ev0.log 2>&1 ) & P1=$!
( nice -n 19 $PY eval47.py run 1 > $L/ev1.log 2>&1 ) & P2=$!
wait $P1; A=$?; wait $P2; B=$?
if [ $A -eq 0 ] && [ $B -eq 0 ] && ls out/eval47/*.fail >/dev/null 2>&1; then touch $L/Q47.FAIL; exit 1; fi
if [ $A -eq 0 ] && [ $B -eq 0 ] && nice -n 19 $PY eval47.py post > $L/post47.log 2>&1; then touch $L/Q47.DONE; else touch $L/Q47.FAIL; fi
