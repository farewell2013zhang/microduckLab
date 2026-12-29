#!/bin/bash
# T51 dev iteration 1: V0 = frozen T50 V3 (reference, new scorer); V1 = V0 + PKT + OWNSEG + ANCH
cd /Users/samsung-pc/MicroduckLab/nav_work/nav/t51; PY=/Users/samsung-pc/MicroduckLab/.venvs/vision-sim/bin/python; L=logs
rm -f $L/QDEV1.DONE $L/QDEV1.FAIL
( nice -n 19 $PY dev51.py V0 > $L/d_V0.log 2>&1 ) & P1=$!
( nice -n 19 $PY dev51.py V1 PKT=1 OWNSEG=1 ANCH=1 > $L/d_V1.log 2>&1 ) & P2=$!
wait $P1 || { touch $L/QDEV1.FAIL; exit 1; }; wait $P2 || { touch $L/QDEV1.FAIL; exit 1; }
touch $L/QDEV1.DONE
