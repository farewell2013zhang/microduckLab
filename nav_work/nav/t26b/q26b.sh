#!/bin/zsh
# t26b/q26b.sh: whole T26b offline queue (rules fixed in HANDOFF; no decisions inside except the fixed V2 fit / V3 threshold / V4 rule).
cd /Users/samsung-pc/MicroduckLab/nav_work/nav/t26b
PY=/Users/samsung-pc/MicroduckLab/.venvs/vision-sim/bin/python; N=/Users/samsung-pc/MicroduckLab/nav_work/nav
fail() { echo "FAIL $1 $(date +%T)" | tee logs/Q26B.FAIL; exit 1; }
dfc() { df -h ~ | tail -1; free=$(df -g ~ | tail -1 | awk '{print $4}'); [ "$free" -lt 8 ] && fail "disk low $free GB"; }
arm() { mkdir -p cache_$1; ./rp26b.sh $1 "NET=Be7f NETCACHE=$N/t26b/cache_$1 $2" > logs/rp_$1.out 2>&1; grep -q "RP26B $1 DONE" logs/rp_$1.out || echo "ARMFAIL $1" >> logs/armfail
       $PY net26b.py $1 $N/t26b/cache_$1 > logs/net_$1.log 2>&1 || echo "NETFAIL $1" >> logs/armfail; }
M4="MSF=pc MSF_MASK=1 MSF_CAP=4"
rm -f logs/armfail logs/Q26B.DONE logs/Q26B.FAIL
echo "R1 $(date +%T)"; dfc
( arm m4r "$M4 MSF_LOGB=1" ) & pa=$!
( arm v1 "$M4 MSF_SPLIT=1" ) & pb=$!
wait $pa; wait $pb; [ -f logs/armfail ] && fail "$(cat logs/armfail | tr '\n' ' ')"
TD=0; for t in t9b t9f1 t9f2 t9f12; do for s in 37 39 42; do
  l=$($PY cmp26b.py out/${t}_l_s$s.trk_rp_m4r.jsonl $N/t26/out/${t}_l_s$s.trk_rp_m4.jsonl); echo "${t}_l_s$s $l" >> res/m4repro.txt
  d=$(echo $l | awk '{print $4}'); TD=$((TD + d)); done; done
echo "m4r vs T26 m4 total diffs $TD" | tee -a res/m4repro.txt; [ $TD -ne 0 ] && fail "m4 repro $TD"
rm -rf cache_m4r
$PY fitw26b.py m4r > res/fitw26b.txt 2>&1 || fail fitw; TEX=$(awk '$1=="TEX"{print $2}' res/fitw26b.txt); echo "R2 $(date +%T) TEX $TEX"; dfc
V2="MSF_WT=$N/t26b/res/wt26b.json"; V3="MSF_BOX=0.25 MSF_BIG=0.02 MSF_TEX=$TEX"; V1="MSF_SPLIT=1"
( arm v2 "$M4 $V2" ) & pa=$!
( arm v3 "$M4 $V3" ) & pb=$!
wait $pa; wait $pb; [ -f logs/armfail ] && fail "$(cat logs/armfail | tr '\n' ' ')"
$PY fin26b.py c3r m4r v1 v2 v3 > res/fin26b_123.txt 2>&1 || fail fin123
$PY v4rule26b.py res/fin26b_123.txt > res/v4rule.txt 2>&1 || fail v4rule
F4=""; for v in $(awk '/^V4/{$1=""; print}' res/v4rule.txt); do case $v in v1) F4="$F4 $V1";; v2) F4="$F4 $V2";; v3) F4="$F4 $V3";; esac; done
echo "R3 $(date +%T) $(cat res/v4rule.txt) -> $F4"; echo "V4FLAGS $F4" >> res/v4rule.txt; dfc
arm v4 "$M4 $F4"; [ -f logs/armfail ] && fail "$(cat logs/armfail | tr '\n' ' ')"
A="v1 v2 v3 v4"
$PY fin26b.py c3r m4r ${=A} > res/fin26b.txt 2>&1 || fail fin
$PY pick26b.py res/fin26b.txt > res/pick26b.txt 2>&1 || fail pick
BB=$(awk '/^BEST/{print $2}' res/pick26b.txt); echo "R4 $(date +%T) best $BB $(awk '/^CLEAR/{print $2}' res/pick26b.txt)"; dfc
for a in m4r ${=A}; do $PY netsum26b.py Be7f $a > res/netsum_$a.txt 2>&1; done
$PY sfres26b.py m4r ${=A} > res/sfres26b.txt 2>&1
$PY sfx26b.py $N/t26b/out m4r ${=A} > res/sfx26b.txt 2>&1 || fail sfx
E=""; for a in m4r ${=A}; do E="$E $a $a"; done
$PY err26b.py c3r Be7f ${=E} > res/err26b.txt 2>&1 || fail err
( for a in ${=A}; do for t in t9b t9f1 t9f2 t9f12; do for s in 37 39 42; do $PY $N/t19/blobs19.py $N/t26b/cache_$a ${t}_l_s$s 20; done; done; done ) > res/blobs26b_raw.txt 2>&1
awk '{k=$2; mb[k]+=$6; ms[k]+=$8; sb[k]+=$10; ss[k]+=$12} END{for(k in mb) printf "BLOBS %-12s mover strong %5.1f%%  static strong %5.1f%% (static blobs %d)\n", k, 100*ms[k]/mb[k], 100*ss[k]/sb[k], sb[k]}' res/blobs26b_raw.txt > res/blobs26b.txt
( for a in ${=A}; do $PY fbchain26b.py $a $N/t26b/cache_$a $([ $a = $BB ] && echo --draw); done ) > res/fbchain26b.txt 2>&1 || fail fbchain
$PY draw26be.py $BB $BB $N/t26b/cache_$BB > logs/draw_$BB.out 2>&1 || fail draw
$PY draw26b.py $BB $N/t26b/cache_$BB > logs/draw26_$BB.out 2>&1 || fail draw26
$PY draw26b.py $BB $N/t26b/cache_$BB --at t9f12_l_s42 2823 >> logs/draw26_$BB.out 2>&1 || fail drawcase
for a in ${=A}; do echo "SFMS $a $(cat out/*.trk_rp_$a.jsonl | $PY -c 'import sys,json,numpy as np; x=[json.loads(l)["T"].get("sf",0) for l in sys.stdin]; print("mean %.2f p90 %.2f" % (np.mean(x), np.percentile(x,90)))')"; done > res/time26b.txt
taskpolicy -c background $PY bench26b.py >> res/time26b.txt 2>&1
dfc
echo "Q26B DONE $(date +%T) best $BB $(awk '/^CLEAR/{print $2}' res/pick26b.txt)" > logs/Q26B.DONE; cat logs/Q26B.DONE
