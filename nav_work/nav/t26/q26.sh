#!/bin/zsh
# t26/q26.sh: whole T26 offline queue (no decisions inside; best m cap by pick26 (fixed rule) -> tile arms at that cap).
cd /Users/samsung-pc/MicroduckLab/nav_work/nav/t26
PY=/Users/samsung-pc/MicroduckLab/.venvs/vision-sim/bin/python; N=/Users/samsung-pc/MicroduckLab/nav_work/nav
fail() { echo "FAIL $1 $(date +%T)" | tee logs/Q26.FAIL; exit 1; }
dfc() { df -h ~ | tail -1; free=$(df -g ~ | tail -1 | awk '{print $4}'); [ "$free" -lt 8 ] && fail "disk low $free GB"; }
arm() { mkdir -p cache_$1; ./rp26.sh $1 "NET=Be7f NETCACHE=$N/t26/cache_$1 $2" > logs/rp_$1.out 2>&1; grep -q "RP26 $1 DONE" logs/rp_$1.out || echo "ARMFAIL $1" >> logs/armfail
       $PY net26.py $1 $N/t26/cache_$1 > logs/net_$1.log 2>&1 || echo "NETFAIL $1" >> logs/armfail; }
rm -f logs/armfail logs/Q26.DONE logs/Q26.FAIL
echo "R1 $(date +%T)"; dfc
( arm sf06 "MSF=sf SF_MAXDEG=0.6"; arm m06 "MSF=pc MSF_MASK=1 MSF_CAP=0.6" ) & pa=$!
( arm m2 "MSF=pc MSF_MASK=1 MSF_CAP=2"; arm m4 "MSF=pc MSF_MASK=1 MSF_CAP=4" ) & pb=$!
wait $pa; wait $pb; [ -f logs/armfail ] && fail "$(cat logs/armfail | tr '\n' ' ')"
$PY fin26.py c3r m06 m2 m4 > res/fin26_m.txt 2>&1 || fail fin_m
$PY pick26.py res/fin26_m.txt > res/pick26_m.txt 2>&1 || fail pick_m
B=$(awk '/^BEST/{print $2}' res/pick26_m.txt); C=${B#m}; CAP=$([ $C = 06 ] && echo 0.6 || echo $C); echo "R2 $(date +%T) best m $B cap $CAP"; dfc
( arm t$C "MSF=tile MSF_MASK=1 MSF_CAP=$CAP" ) & pa=$!
( arm tw$C "MSF=tile MSF_MASK=1 MSF_CAP=$CAP MSF_W=0.5" ) & pb=$!
wait $pa; wait $pb; [ -f logs/armfail ] && fail "$(cat logs/armfail | tr '\n' ' ')"
A="sf06 m06 m2 m4 t$C tw$C"
$PY fin26.py c3r ${=A} > res/fin26.txt 2>&1 || fail fin
$PY pick26.py res/fin26.txt > res/pick26.txt 2>&1 || fail pick
BB=$(awk '/^BEST/{print $2}' res/pick26.txt); echo "R3 $(date +%T) final best $BB $(awk '/^CLEAR/{print $2}' res/pick26.txt)"; dfc
for a in ${=A}; do $PY netsum26.py Be7f $a > res/netsum_$a.txt 2>&1; done
$PY sfres26.py ${=A} > res/sfres26.txt 2>&1 || fail sfres
$PY sfx26.py $N/t26/out ${=A} > res/sfx26.txt 2>&1 || fail sfx
E=""; for a in ${=A}; do E="$E $a $a"; done
$PY err26.py c3r Be7f ${=E} > res/err26.txt 2>&1 || fail err
( for c in $N/t19/cache_real $N/t26/cache_$BB $N/t26/cache_sf06; do for t in t9b t9f1 t9f2 t9f12; do for s in 37 39 42; do $PY $N/t19/blobs19.py $c ${t}_l_s$s 20; done; done; done ) > res/blobs26_raw.txt 2>&1
awk '{k=$2; mb[k]+=$6; ms[k]+=$8; sb[k]+=$10; ss[k]+=$12} END{for(k in mb) printf "BLOBS %-12s mover strong %5.1f%%  static strong %5.1f%% (static blobs %d)\n", k, 100*ms[k]/mb[k], 100*ss[k]/sb[k], sb[k]}' res/blobs26_raw.txt > res/blobs26.txt
( for a in ${=A}; do $PY fbchain26.py $a $N/t26/cache_$a $([ $a = $BB ] && echo --draw); done ) > res/fbchain26.txt 2>&1 || fail fbchain
$PY fbchain26.py c3r $N/t19/cache_real >> res/fbchain26.txt 2>&1
$PY draw26e.py $BB $BB $N/t26/cache_$BB > logs/draw_$BB.out 2>&1 || fail draw
$PY draw26.py $BB $N/t26/cache_$BB > logs/draw26_$BB.out 2>&1 || fail draw26
taskpolicy -c background $PY bench26.py > res/time26.txt 2>&1
dfc
echo "Q26 DONE $(date +%T) best $BB $(awk '/^CLEAR/{print $2}' res/pick26.txt)" > logs/Q26.DONE; cat logs/Q26.DONE
