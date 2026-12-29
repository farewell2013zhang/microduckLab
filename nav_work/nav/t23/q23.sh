#!/bin/zsh
# t23/q23.sh: whole remaining T23 queue (no decisions inside). Waits for chain1 (Pt23e training), then
#  A: [train Pt23b] || [replay pe (Pt23e) then gate Pt23e]      B: [replay pb (Pt23b)] || [gate Pt23b]
#  C: net stats, tables, errors, stop split, drawings, E-core timing; delete training scenes. Writes logs/Q23.DONE or logs/Q23.FAIL.
cd /Users/samsung-pc/MicroduckLab/nav_work/nav/t23
PY=/Users/samsung-pc/MicroduckLab/.venvs/vision-sim/bin/python; N=/Users/samsung-pc/MicroduckLab/nav_work/nav
fail() { echo "FAIL $1 $(date +%T)" | tee logs/Q23.FAIL; exit 1; }
dfc() { df -h ~ | tail -1; free=$(df -g ~ | tail -1 | awk '{print $4}'); [ "$free" -lt 8 ] && fail "disk low $free GB"; }
while pgrep -f "[c]hain1.sh" >/dev/null; do sleep 120; done
[ -f $N/../../vision-sim/models/motion_net/Pt23e/last.pt ] || [ -f /Users/samsung-pc/MicroduckLab/vision-sim/models/motion_net/Pt23e/last.pt ] || fail "Pt23e training"
echo "A start $(date +%T)"; dfc
./run_t23.sh Pt23b Be7f 1 > logs/run_Pt23b.out 2>&1 &
pa=$!
( ./rp23.sh pe "NET=Pt23e NETCACHE=$N/t23/cache_Pt23e" > logs/rp_pe.out 2>&1; ./gate23.sh Pt23e Et13e3 > logs/gate_Pt23e.out 2>&1 ) &
pb=$!
mkdir -p cache_Pt23e cache_Pt23b
wait $pa; wait $pb
[ -f /Users/samsung-pc/MicroduckLab/vision-sim/models/motion_net/Pt23b/last.pt ] || fail "Pt23b training"
grep -q "RP23 pe DONE" logs/rp_pe.out || fail "replay pe"
echo "B start $(date +%T)"; dfc
./rp23.sh pb "NET=Pt23b NETCACHE=$N/t23/cache_Pt23b" > logs/rp_pb.out 2>&1 &
pa=$!
./gate23.sh Pt23b Be7f > logs/gate_Pt23b.out 2>&1 &
pb=$!
wait $pa; wait $pb
grep -q "RP23 pb DONE" logs/rp_pb.out || fail "replay pb"
echo "C start $(date +%T)"; dfc
$PY net23.py Pt23e $N/t23/cache_Pt23e > logs/net_Pt23e.log 2>&1 || fail net23e
$PY net23.py Pt23b $N/t23/cache_Pt23b > logs/net_Pt23b.log 2>&1 || fail net23b
$PY netsum23.py Et13e3 Pt23e > res/netsum_e.txt 2>&1; $PY netsum23.py Be7f Pt23b > res/netsum_b.txt 2>&1; $PY netsum23.py Be7f Pt23e > res/netsum_be.txt 2>&1
$PY fin23.py c3r e3 pe pb > res/fin23.txt 2>&1 || fail fin23
$PY fin23.py e3 pe > res/fin23_e3.txt 2>&1
$PY err23.py c3r Be7f e3 Et13e3 pe Pt23e pb Pt23b > res/err23.txt 2>&1 || fail err23
for a in c3r e3 pe pb; do $PY stop23.py $a; done > res/stop23.txt 2>&1
for a in pe pb; do c=Pt23e; [ $a = pb ] && c=Pt23b
  $PY draw23e.py $a $c $N/t23/cache_$c > logs/draw_$a.out 2>&1
  $PY draw23s.py $a $N/t23/cache_$c c3r $N/t19/cache_real > logs/draws_$a.out 2>&1; done
./time23.sh Pt23e > logs/time23.out 2>&1
rm -rf data/train; dfc
echo "Q23 DONE $(date +%T)" > logs/Q23.DONE; cat logs/Q23.DONE
