#!/bin/bash
# T49 dev queue (tune only): short-step cache, then dev variants 2 at a time -> logs/dev49.txt ; QDEV.DONE / QDEV.FAIL
cd /Users/samsung-pc/MicroduckLab/nav_work/nav/t49; PY=/Users/samsung-pc/MicroduckLab/.venvs/vision-sim/bin/python
rm -f logs/QDEV.DONE logs/QDEV.FAIL; df -h /Users/samsung-pc | tail -1 >> logs/qdev.out
fail() { echo "FAIL $1" >> logs/qdev.out; touch logs/QDEV.FAIL; exit 1; }
pair() { ( nice -n 19 $PY dev49.py $1 > logs/d_${1%% *}.log 2>&1 ) & A=$!; ( nice -n 19 $PY dev49.py $2 > logs/d_${2%% *}.log 2>&1 ) & B=$!; wait $A || fail "$1"; wait $B || fail "$2"; }
( nice -n 19 $PY build_s49.py 0 > logs/bs0.log 2>&1 ) & A=$!; ( nice -n 19 $PY build_s49.py 1 > logs/bs1.log 2>&1 ) & B=$!; wait $A || fail bs0; wait $B || fail bs1
df -h /Users/samsung-pc | tail -1 >> logs/qdev.out
pair "V0" "V1 TRAJ3=1"
pair "V2 TRAJ3=1 WINU=1" "V3 TRAJ3=1 WINU=1 BORDER=1"
pair "V4 TRAJ3=1 WINU=1 BORDER=1 CHAIN=1" "V5 TRAJ3=1 WINU=1 BORDER=1 CHAIN=1 STOPF=1"
pair "V6 TRAJ3=1 WINU=1 BORDER=1 CHAIN=3 STOPF=1" "V7 TRAJ3=1 BORDER=1 CHAIN=1 STOPF=1"
touch logs/QDEV.DONE
