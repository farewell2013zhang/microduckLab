#!/bin/zsh
export GDATA=4 CAMYAW=1 OVL=1 OVF=0.5 SEEDSUF=L3 ODOKEY=d_odom
PY=/Users/samsung-pc/MicroduckLab/.venvs/vision-sim/bin/python3
$PY ../g4/lm.py 8 9 > lm.log 2>&1 && $PY ../g4/lm2.py 8 9 > lm2.log 2>&1 && OUT=tofver_ovl.npz $PY ../g4/tofver.py 8 9 > tofver.log 2>&1 && $PY st2.py tofver_ovl.npz 8 9 > st2.log 2>&1
echo GO DONE >> st2.log
