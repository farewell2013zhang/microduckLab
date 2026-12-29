#!/bin/bash
cd /Users/samsung-pc/MicroduckLab/nav_work/nav/t51; PY=/Users/samsung-pc/MicroduckLab/.venvs/vision-sim/bin/python
( nice $PY diag51.py rug t42v_l_s233 2290 2380 > logs/diag_rug.txt 2>&1 ) & P1=$!
( nice $PY diag51.py b218 t42v_l_s218 6250 6290 > logs/diag_b218.txt 2>&1; nice $PY diag51.py b233 t42v_l_s233 6555 6600 > logs/diag_b233.txt 2>&1 ) & P2=$!
wait $P1; wait $P2; touch logs/QDIAG.DONE
