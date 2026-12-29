#!/bin/zsh
# t26b/q26b.sh: whole T26b offline queue (rules fixed in HANDOFF; no decisions inside except the fixed V2 fit / V3 threshold / V4 rule).
cd /Users/samsung-pc/MicroduckLab/nav_work/nav/t26b
PY=/Users/samsung-pc/MicroduckLab/.venvs/vision-sim/bin/python; N=/Users/samsung-pc/MicroduckLab/nav_work/nav
fail() { echo "FAIL $1 $(date +%T)" | tee logs/Q26B3.FAIL; exit 1; }
dfc() { df -h ~ | tail -1; free=$(df -g ~ | tail -1 | awk '{print $4}'); [ "$free" -lt 8 ] && fail "disk low $free GB"; }
arm() { mkdir -p cache_$1; ./rp26b.sh $1 "NET=Be7f NETCACHE=$N/t26b/cache_$1 $2" > logs/rp_$1.out 2>&1; grep -q "RP26B $1 DONE" logs/rp_$1.out || echo "ARMFAIL $1" >> logs/armfail
       $PY net26b.py $1 $N/t26b/cache_$1 > logs/net_$1.log 2>&1 || echo "NETFAIL $1" >> logs/armfail; }
M4="MSF=pc MSF_MASK=1 MSF_CAP=4"
A="v1 v2 v3 v4"; BB=v1
$PY draw26b.py v3 $N/t26b/cache_v3 > logs/draw26_v3.out 2>&1 || fail draw26v3
$PY draw26b.py v3 $N/t26b/cache_v3 --at t9f12_l_s42 2823 >> logs/draw26_v3.out 2>&1 || fail drawcase3
$PY draw26b.py $BB $N/t26b/cache_$BB --at t9f12_l_s42 2823 > logs/drawcase_$BB.out 2>&1 || fail drawcase
for a in ${=A}; do echo "SFMS $a $(cat out/*.trk_rp_$a.jsonl | $PY -c 'import sys,json,numpy as np; x=[json.loads(l)["T"].get("sf",0) for l in sys.stdin]; print("mean %.2f p90 %.2f" % (np.mean(x), np.percentile(x,90)))')"; done > res/time26b.txt
taskpolicy -c background $PY bench26b.py >> res/time26b.txt 2>&1
dfc
echo "Q26B3 DONE $(date +%T) best $BB $(awk '/^CLEAR/{print $2}' res/pick26b.txt)" > logs/Q26B3.DONE; cat logs/Q26B3.DONE
