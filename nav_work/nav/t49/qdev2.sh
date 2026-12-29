#!/bin/bash
# T49 dev queue 2 (tune only): user-rule variants -> logs/dev49.txt ; QDEV2.DONE / QDEV2.FAIL
cd /Users/samsung-pc/MicroduckLab/nav_work/nav/t49; PY=/Users/samsung-pc/MicroduckLab/.venvs/vision-sim/bin/python
rm -f logs/QDEV2.DONE logs/QDEV2.FAIL; df -h /Users/samsung-pc | tail -1 >> logs/qdev.out
fail() { echo "FAIL $1" >> logs/qdev.out; touch logs/QDEV2.FAIL; exit 1; }
pair() { ( nice -n 19 $PY dev49.py $1 > logs/d_${1%% *}.log 2>&1 ) & A=$!; ( nice -n 19 $PY dev49.py $2 > logs/d_${2%% *}.log 2>&1 ) & B=$!; wait $A || fail "$1"; wait $B || fail "$2"; }
BV="TRAJ3=1 WINU=2 BORDER=1 CHAIN=3 STOPF=1 SIZEK=0.07"
pair "W1 $BV OWN=2" "W2 $BV OWN=2 LINKGAP2=8 JIT=8"
pair "W3 $BV" "W4 $BV OWN=2 LINKGAP2=8"
touch logs/QDEV2.DONE
