#!/bin/bash
# T49 dev iteration 1 for the s218 8746 still-box fix: W5/W6 = W2 + OWN=3 (rule-3 across-edge ownership), OWNA 8 / 16
cd /Users/samsung-pc/MicroduckLab/nav_work/nav/t49; PY=/Users/samsung-pc/MicroduckLab/.venvs/vision-sim/bin/python; L=logs
rm -f $L/QDEV3.DONE $L/QDEV3.FAIL
W2="TRAJ3=1 WINU=2 BORDER=1 CHAIN=3 STOPF=1 SIZEK=0.07 LINKGAP2=8 JIT=8"
( nice -n 19 $PY dev49.py W5 $W2 OWN=3 OWNA=8 > $L/d_W5.log 2>&1 ) & P1=$!
( nice -n 19 $PY dev49.py W6 $W2 OWN=3 OWNA=16 > $L/d_W6.log 2>&1 ) & P2=$!
wait $P1 || { touch $L/QDEV3.FAIL; exit 1; }; wait $P2 || { touch $L/QDEV3.FAIL; exit 1; }
touch $L/QDEV3.DONE
