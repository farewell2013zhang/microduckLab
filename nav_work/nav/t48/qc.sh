#!/bin/bash
cd /Users/samsung-pc/MicroduckLab/nav_work/nav/t48
PY=/Users/samsung-pc/MicroduckLab/.venvs/vision-sim/bin/python
rm -f logs/QC.DONE logs/QC.FAIL
( nice -n 19 $PY devset48.py cache 0 > logs/c0.log 2>&1 ) & P1=$!
( nice -n 19 $PY devset48.py cache 1 > logs/c1.log 2>&1 ) & P2=$!
wait $P1; A=$?; wait $P2; B=$?
if [ $A -eq 0 ] && [ $B -eq 0 ]; then touch logs/QC.DONE; else touch logs/QC.FAIL; fi
