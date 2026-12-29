#!/bin/bash
cd /Users/samsung-pc/MicroduckLab/nav_work/nav/t51; PY=/Users/samsung-pc/MicroduckLab/.venvs/vision-sim/bin/python; X="PKT=1 OWNSEG=1 ANCH=1"
( nice $PY diag51.py n218 t42v_l_s218 6250 6290 $X > logs/p_n218.txt 2>&1 ) & P1=$!
( nice $PY diag51.py n217 t42v_l_s217 7440 7490 $X > logs/p_n217.txt 2>&1 ) & P2=$!
wait $P1; wait $P2; touch logs/QP1.DONE
