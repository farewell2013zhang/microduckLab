#!/bin/zsh
# t24/q24.sh: whole T24 queue (no decisions inside; the 'best' setting is chosen by pick24.py with the fixed rule).
# P1: 6 fused replays (2 lanes, cache miss = Be7f + fusion) + c3s0 (SHOLD off, t19 cache hit). P2: best_s0 (SHOLD off, cache hit).
# P3: tables, net level, errors, stops, false-blob chains, drawings, timing. Markers logs/Q24.DONE / logs/Q24.FAIL.
cd /Users/samsung-pc/MicroduckLab/nav_work/nav/t24
PY=/Users/samsung-pc/MicroduckLab/.venvs/vision-sim/bin/python; N=/Users/samsung-pc/MicroduckLab/nav_work/nav
fail() { echo "FAIL $1 $(date +%T)" | tee logs/Q24.FAIL; exit 1; }
dfc() { df -h ~ | tail -1; free=$(df -g ~ | tail -1 | awk '{print $4}'); [ "$free" -lt 8 ] && fail "disk low $free GB"; }
typeset -A F; F=(fa15 a:0.9491 fa30 a:0.9742 fa60 a:0.9870 fb15 b:0.9491:0.95 fb30 b:0.9742:0.95 fb60 b:0.9870:0.95)
arm() { mkdir -p cache_$1; ./rp24.sh $1 "NET=Be7f NETCACHE=$N/t24/cache_$1 FUSE=${F[$1]}" > logs/rp_$1.out 2>&1; grep -q "RP24 $1 DONE" logs/rp_$1.out || echo "ARMFAIL $1" >> logs/armfail; }
echo "P1 start $(date +%T)"; dfc; rm -f logs/armfail
( arm fa30; arm fa15; arm fa60 ) &
pa=$!
( arm fb30; arm fb15; arm fb60; ./rp24.sh c3s0 "NET=Be7f NETCACHE=$N/t19/cache_real SHOLD=0" > logs/rp_c3s0.out 2>&1 ) &
pb=$!
wait $pa; wait $pb
[ -f logs/armfail ] && fail "$(cat logs/armfail | tr '\n' ' ')"
grep -q "RP24 c3s0 DONE" logs/rp_c3s0.out || fail "c3s0"
echo "P2 start $(date +%T)"; dfc
$PY fin24.py c3r fa15 fa30 fa60 fb15 fb30 fb60 c3s0 > res/fin24.txt 2>&1 || fail fin24
$PY pick24.py res/fin24.txt > res/pick24.txt 2>&1 || fail pick24
B=$(awk '/^BEST/{print $2}' res/pick24.txt); echo "best $B"
./rp24.sh ${B}_s0 "NET=Be7f NETCACHE=$N/t24/cache_$B SHOLD=0" > logs/rp_${B}_s0.out 2>&1 || fail "${B}_s0"
$PY fin24.py c3s0 ${B}_s0 > res/fin24_s0.txt 2>&1; $PY fin24.py c3r ${B}_s0 > res/fin24_bs0_vs_c3r.txt 2>&1; $PY fin24.py ${B}_s0 $B > res/fin24_shold_on_best.txt 2>&1
echo "P3 start $(date +%T)"; dfc
for g in "fa15 fa30 fa60" "fb15 fb30 fb60"; do ( for a in ${=g}; do $PY net24.py $a $N/t24/cache_$a > logs/net_$a.log 2>&1 || echo "NETFAIL $a" >> logs/armfail; done ) & ; done; wait
[ -f logs/armfail ] && fail "net24 $(cat logs/armfail | tr '\n' ' ')"
for a in fa15 fa30 fa60 fb15 fb30 fb60; do $PY netsum24.py Be7f $a > res/netsum_$a.txt 2>&1; done
$PY err24.py c3r Be7f fa15 fa15 fa30 fa30 fa60 fa60 fb15 fb15 fb30 fb30 fb60 fb60 c3s0 Be7f ${B}_s0 $B > res/err24.txt 2>&1 || fail err24
for a in c3r fa15 fa30 fa60 fb15 fb30 fb60 c3s0 ${B}_s0; do $PY stop24.py $a; done > res/stop24.txt 2>&1
for a in fa15 fa30 fa60 fb15 fb30 fb60; do echo "== $a"; $PY draw24s.py $a $N/t24/cache_$a c3r $N/t19/cache_real 2>&1 | grep -v "^/Users"; done > res/stopev24.txt
$PY draw24s.py ${B}_s0 $N/t24/cache_$B c3s0 $N/t19/cache_real > logs/draws_${B}_s0.out 2>&1
( $PY fbchain24.py Be7f $N/t19/cache_real --draw; for a in fa15 fa30 fa60 fb15 fb30 fb60; do $PY fbchain24.py $a $N/t24/cache_$a $([ $a = $B ] && echo --draw); done ) > res/fbchain24.txt 2>&1 || fail fbchain
$PY draw24e.py $B $B $N/t24/cache_$B > logs/draw_$B.out 2>&1; $PY draw24e.py c3r Be7f $N/t19/cache_real > logs/draw_c3r.out 2>&1
for k in 1 2; do for f in a:0.9742 b:0.9742:0.95; do taskpolicy -c background $PY time24.py $f; done; done > res/time24.txt 2>&1
dfc
echo "Q24 DONE $(date +%T) best $B" > logs/Q24.DONE; cat logs/Q24.DONE
