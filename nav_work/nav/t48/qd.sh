#!/bin/bash
cd /Users/samsung-pc/MicroduckLab/nav_work/nav/t48
PY=/Users/samsung-pc/MicroduckLab/.venvs/vision-sim/bin/python
rm -f logs/QD.DONE logs/QD.FAIL
( nice -n 19 $PY diag48.py run 0 > logs/d0.log 2>&1 ) & P1=$!
( nice -n 19 $PY diag48.py run 1 > logs/d1.log 2>&1 ) & P2=$!
wait $P1; A=$?; wait $P2; B=$?
if [ $A -eq 0 ] && [ $B -eq 0 ] && nice -n 19 $PY diag48.py sum > logs/dsum.log 2>&1; then touch logs/QD.DONE; else touch logs/QD.FAIL; fi
