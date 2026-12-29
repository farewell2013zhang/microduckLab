#!/bin/zsh
# t30/q30.sh: T30 offline sweep. ToF caches -> 0-diff gates -> 14 stage-1 arms (2 lanes) -> fin/pick -> stage 2 (tof + COMB arms)
# -> fin/pick over all -> seg30 per route -> N30 counts -> E-core proxy timing c3m3 vs BEST. Marker logs/Q30.DONE|FAIL.
cd /Users/samsung-pc/MicroduckLab/nav_work/nav/t30; PY=/Users/samsung-pc/MicroduckLab/.venvs/vision-sim/bin/python; N=/Users/samsung-pc/MicroduckLab/nav_work/nav
fail() { echo "FAIL $1 $(date +%T)"; echo "$1" > logs/Q30.FAIL; exit 1; }
dfc() { free=$(df -g /System/Volumes/Data | tail -1 | awk '{print $4}'); [ "$free" -lt 8 ] && fail "disk $free GB"; echo "disk $free GB $(date +%T)"; }
rm -f logs/Q30.DONE logs/Q30.FAIL
TOF="TOFV=0.6931:0.6931:0:3"
E=(VPY_DIR=$N/t19/vpy_t19 COAST_H=1 COAST_CONF=6 COAST_YOUNG=2 COAST_OFF=4 COAST_VDECAY=0.85 VPY_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 REALSTEP=real TRUST=ev:4:1:3:30 ACQ=gap:2:22:4:2 SHOLD=mem:150:0:1:0.5 NETCACHE=$N/t19/cache_real FEAT=0 FIX=epi:mean:0.1:touch=0.03 APP=llr:0.5:0.1:3:c APP_IMPL=py MEARN=1 MFAIL=1 MUNK=1 OUTD=$N/t30/chk)
dfc
echo "== tof caches $(date +%T)"
for a in t9b t9f1 t9f2 t9f12; do for s in 37 39 42; do (cd $N/t29 && $PY -c "import sys; sys.path.insert(0,'.'); import tof29; tof29.rec('${a}_l_s$s')") || fail "tof cache ${a}_l_s$s"; done; done
echo "== gates $(date +%T)"
(env $E $PY trk_r30.py t9b_l_s37 $N/t9/runs rp_goff > logs/gate_off.log 2>&1) & pa=$!
env $E NUQ=0.5 NUQR=4 $PY trk_r30.py t9b_l_s37 $N/t9/runs rp_gnt4 > logs/gate_nt4.log 2>&1 || fail "gate nt4 run"
wait $pa || fail "gate off run"
$PY ../t29/cmp29.py chk/t9b_l_s37.trk_rp_goff.jsonl ../t29/out/t9b_l_s37.trk_rp_c3c.jsonl > res/gates30.txt
$PY ../t29/cmp29.py chk/t9b_l_s37.trk_rp_gnt4.jsonl ../t29/out/t9b_l_s37.trk_rp_nt4.jsonl >> res/gates30.txt
cat res/gates30.txt; [ $(grep -c "diffs 0 " res/gates30.txt) -eq 2 ] || fail "gates not 0-diff"
echo "== stage 1 $(date +%T)"; dfc
lane() { for nm in "$@"; do X=$(grep "^$nm|" arms.txt | cut -d'|' -f2); ./rp30.sh $nm "$X" > logs/rp_$nm.out 2>&1; done }
lane m5a3 m5a4 m6a3 m6a4 m8a3 m8a4 m5a5 & pa=$!
lane m6a5 d4 d5 ds4 ds5 tq4 tq3
wait $pa
S1=(m5a3 m5a4 m6a3 m6a4 m8a3 m8a4 m5a5 m6a5 d4 d5 ds4 ds5 tq4 tq3)
for a in $S1; do grep -q "RP30 $a DONE" logs/rp_$a.out || fail "replay $a"; done
$PY fin30.py c3c tof nt4 $S1 > res/fin30_s1.txt 2>&1 || fail fin1
$PY pick30.py res/fin30_s1.txt tof,nt4 > res/pick30_s1.txt 2>&1 || fail pick1
cat res/pick30_s1.txt
CB=($(grep '^COMB' res/pick30_s1.txt | cut -d' ' -f2-)); [ ${#CB} -eq 0 ] && CB=($(grep '^MILD' res/pick30_s1.txt | cut -d' ' -f2))
echo "== stage 2 tof + $CB $(date +%T)"; dfc
S2=()
for c in $CB; do [ "$c" = NONE ] && continue; X=$(grep "^$c|" arms.txt | cut -d'|' -f2); echo "t$c|$X $TOF" >> arms.txt; S2+=(t$c); done
pids=()
for a in $S2; do X=$(grep "^$a|" arms.txt | cut -d'|' -f2); ./rp30.sh $a "$X" > logs/rp_$a.out 2>&1 & pids+=($!); done
for p in $pids; do wait $p; done
for a in $S2; do grep -q "RP30 $a DONE" logs/rp_$a.out || fail "replay $a"; done
$PY fin30.py c3c tof nt4 $S1 $S2 > res/fin30.txt 2>&1 || fail fin
$PY pick30.py res/fin30.txt tof,nt4 > res/pick30.txt 2>&1 || fail pick
for a in c3c tof nt4 $S1 $S2; do echo "== $a"; $PY seg30.py $a; done > res/seg30.txt 2>&1 || fail seg
for a in $S1 $S2; do echo "$a $(grep -h 'N30' logs/trk_*_$a.log | tr '\n' ' ')"; done > res/n30.txt
BEST=$(grep '^BEST' res/pick30.txt | cut -d' ' -f2); [ "$BEST" = NONE ] && BEST=$(grep '^MILD' res/pick30.txt | cut -d' ' -f2)
echo "== timing c3m3 vs $BEST $(date +%T)"
XB=$(grep "^$BEST|" arms.txt | cut -d'|' -f2)
for a in c3t bt; do X=""; [ $a = bt ] && X="$XB"
  env $E ${=X} F1MAX=3000 taskpolicy -b $PY trk_r30.py t9b_l_s37 $N/t9/runs rp_$a > logs/time_$a.log 2>&1 || fail "time $a"; done
for a in c3t bt; do echo "TIME $a ($([ $a = bt ] && echo $BEST || echo c3m3)) trust ms/frame $(cat chk/t9b_l_s37.trk_rp_$a.jsonl | $PY -c 'import sys,json,numpy as np; x=[json.loads(l)["T"].get("tr",0) for l in sys.stdin]; print("mean %.3f p50 %.3f p95 %.3f" % (np.mean(x), np.percentile(x,50), np.percentile(x,95)))')"; done > res/time30.txt
echo "Q30 DONE $(date +%T) $(grep '^BEST' res/pick30.txt) timed $BEST" > logs/Q30.DONE; cat logs/Q30.DONE
