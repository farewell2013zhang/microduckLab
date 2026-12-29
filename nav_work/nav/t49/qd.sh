#!/bin/bash
cd /Users/samsung-pc/MicroduckLab/nav_work/nav/t49; PY=/Users/samsung-pc/MicroduckLab/.venvs/vision-sim/bin/python
rm -f logs/QD.DONE logs/QD.FAIL
( nice -n 19 $PY diag49.py run 0 > logs/diag0.log 2>&1 ) & P1=$!
( nice -n 19 $PY diag49.py run 1 > logs/diag1.log 2>&1 ) & P2=$!
wait $P1 && wait $P2 && touch logs/QD.DONE || touch logs/QD.FAIL
