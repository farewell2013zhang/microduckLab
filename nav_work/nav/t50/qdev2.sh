#!/bin/bash
# T50 dev iteration 2: V3 = V1 + INT + LRING + RRMAX=10.5 + BANC (rule c) + LDIR; V4 = V3 + APER (aperture veto); OWN=3 and PARA dropped
cd /Users/samsung-pc/MicroduckLab/nav_work/nav/t50; PY=/Users/samsung-pc/MicroduckLab/.venvs/vision-sim/bin/python; L=logs
rm -f $L/QDEV2.DONE $L/QDEV2.FAIL
B="ZSH=3 ZSHM=6 CARRYZ=1 INT=1 LRING=1 RRMAX=10.5 BANC=1 LDIR=1"
( nice -n 19 $PY dev50.py V3 $B > $L/d_V3.log 2>&1 ) & P1=$!
( nice -n 19 $PY dev50.py V4 $B APER=1 > $L/d_V4.log 2>&1 ) & P2=$!
wait $P1 || { touch $L/QDEV2.FAIL; exit 1; }; wait $P2 || { touch $L/QDEV2.FAIL; exit 1; }
touch $L/QDEV2.DONE
