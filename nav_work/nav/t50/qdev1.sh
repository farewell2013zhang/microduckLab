#!/bin/bash
# T50 dev iteration 1: V1 = W2 (frozen T49) + leak fix (ZSH=3 shared-edge zones + bleed margin 6, CARRYZ whole-zone hole fill), metrics logged;
# V2 = V1 + OWN=3 OWNA=8 + INT + LRING + PARA vetoes
cd /Users/samsung-pc/MicroduckLab/nav_work/nav/t50; PY=/Users/samsung-pc/MicroduckLab/.venvs/vision-sim/bin/python; L=logs
rm -f $L/QDEV1.DONE $L/QDEV1.FAIL
B="ZSH=3 ZSHM=6 CARRYZ=1"
( nice -n 19 $PY dev50.py V1 $B > $L/d_V1.log 2>&1 ) & P1=$!
( nice -n 19 $PY dev50.py V2 $B OWN=3 OWNA=8 INT=1 LRING=1 PARA=1 > $L/d_V2.log 2>&1 ) & P2=$!
wait $P1 || { touch $L/QDEV1.FAIL; exit 1; }; wait $P2 || { touch $L/QDEV1.FAIL; exit 1; }
touch $L/QDEV1.DONE
