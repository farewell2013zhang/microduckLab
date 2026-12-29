#!/bin/zsh
# t25/q25.sh: whole T25 Part A offline queue (no decisions inside; best of g1/g2/g3 by pick25 with the fixed rule, then best at T=3 s).
cd /Users/samsung-pc/MicroduckLab/nav_work/nav/t25
PY=/Users/samsung-pc/MicroduckLab/.venvs/vision-sim/bin/python; N=/Users/samsung-pc/MicroduckLab/nav_work/nav
fail() { echo "FAIL $1 $(date +%T)" | tee logs/Q25.FAIL; exit 1; }
dfc() { df -h ~ | tail -1; free=$(df -g ~ | tail -1 | awk '{print $4}'); [ "$free" -lt 8 ] && fail "disk low $free GB"; }
F60=b:0.9870:0.95; F30=b:0.9742:0.95
arm() { mkdir -p cache_$1; ./rp25.sh $1 "NET=Be7f NETCACHE=$N/t25/cache_$1 FUSE=$2 GATE=$3" > logs/rp_$1.out 2>&1; grep -q "RP25 $1 DONE" logs/rp_$1.out || echo "ARMFAIL $1" >> logs/armfail; }
net() { $PY net25.py $1 $N/t25/cache_$1 > logs/net_$1.log 2>&1 || echo "NETFAIL $1" >> logs/armfail; }
rm -f logs/armfail logs/Q25.DONE logs/Q25.FAIL
echo "R1 $(date +%T)"; dfc
( arm g1_60 $F60 g1; arm g3_60 $F60 g3 ) & pa=$!
( arm g2_60 $F60 g2; net g2_60 ) & pb=$!
wait $pa; wait $pb; [ -f logs/armfail ] && fail "$(cat logs/armfail | tr '\n' ' ')"
$PY fin25.py c3r g1_60 g2_60 g3_60 > res/fin25_r1.txt 2>&1 || fail fin_r1
$PY pick25.py res/fin25_r1.txt > res/pick25_r1.txt 2>&1 || fail pick_r1
B=$(awk '/^BEST/{print $2}' res/pick25_r1.txt); G=${B%_60}; echo "R2 $(date +%T) best $B"; dfc
( arm ${G}_30 $F30 $G; net ${G}_30 ) & pa=$!
( net g1_60; net g3_60 ) & pb=$!
wait $pa; wait $pb; [ -f logs/armfail ] && fail "$(cat logs/armfail | tr '\n' ' ')"
A="g1_60 g2_60 g3_60 ${G}_30"
$PY fin25.py c3r ${=A} > res/fin25.txt 2>&1 || fail fin
$PY pick25.py res/fin25.txt > res/pick25.txt 2>&1 || fail pick
BB=$(awk '/^BEST/{print $2}' res/pick25.txt); echo "R3 $(date +%T) final best $BB"; dfc
for a in ${=A}; do $PY netsum25.py Be7f $a > res/netsum_$a.txt 2>&1; done
$PY err25.py c3r Be7f g1_60 g1_60 g2_60 g2_60 g3_60 g3_60 ${G}_30 ${G}_30 > res/err25.txt 2>&1 || fail err
for a in c3r fb60 ${=A}; do $PY stop25.py $a; done > res/stop25.txt 2>&1
$PY draw25s.py $BB $N/t25/cache_$BB c3r $N/t19/cache_real > res/stopev25.txt 2>&1
( for a in ${=A}; do $PY fbchain25.py $a $N/t25/cache_$a $([ $a = $BB ] && echo --draw); done ) > res/fbchain25.txt 2>&1 || fail fbchain
$PY draw25e.py $BB $BB $N/t25/cache_$BB > logs/draw_$BB.out 2>&1 || fail draw
grep GATESTAT logs/trk_*_$BB.log > res/gatestat_$BB.txt
dfc
echo "Q25 DONE $(date +%T) best $BB $(awk '/^CLEAR/{print $2}' res/pick25.txt)" > logs/Q25.DONE; cat logs/Q25.DONE
