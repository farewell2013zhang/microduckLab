#!/bin/zsh
# t29/q29b.sh: step 2 = arms tof / nt4 / b4 / b3 on the 12 tuning recs (vs c3c = c3m3), fin/pick/seg, E-core proxy timing, C measurement. Marker logs/Q29B.DONE|FAIL.
cd /Users/samsung-pc/MicroduckLab/nav_work/nav/t29; PY=/Users/samsung-pc/MicroduckLab/.venvs/vision-sim/bin/python; N=/Users/samsung-pc/MicroduckLab/nav_work/nav
fail() { echo "FAIL $1"; touch logs/Q29B.FAIL; exit 1; }
rm -f logs/Q29B.DONE logs/Q29B.FAIL
free=$(df -g /System/Volumes/Data | tail -1 | awk '{print $4}'); [ "$free" -lt 8 ] && fail "disk $free GB"
TOF="TOFV=0.6931:0.6931:0:3"
./rp29.sh tof "$TOF" > logs/rp_tof.out 2>&1 & pa=$!
./rp29.sh nt4 "NUQ=0.5 NUQR=4" > logs/rp_nt4.out 2>&1
wait $pa
./rp29.sh b4 "NUQ=0.5 NUQR=4 $TOF" > logs/rp_b4.out 2>&1 & pa=$!
./rp29.sh b3 "NUQ=0.5 NUQR=3 $TOF" > logs/rp_b3.out 2>&1
wait $pa
for a in tof nt4 b4 b3; do grep -q "RP29 $a DONE" logs/rp_$a.out || fail "replay $a"; done
$PY fin29.py c3c tof nt4 b4 b3 > res/fin29.txt 2>&1 || fail fin
$PY pick29.py res/fin29.txt > res/pick29.txt 2>&1 || fail pick
for a in c3c tof nt4 b4 b3; do echo "== $a"; $PY seg29.py $a; done > res/seg29_arms.txt 2>&1 || fail seg
for a in tof nt4 b4 b3; do echo "$a $(grep -h N29 logs/trk_*_$a.log | tr '\n' ' ')"; done > res/n29.txt
E=(VPY_DIR=$N/t19/vpy_t19 COAST_H=1 COAST_CONF=6 COAST_YOUNG=2 COAST_OFF=4 COAST_VDECAY=0.85 VPY_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 REALSTEP=real TRUST=ev:4:1:3:30 ACQ=gap:2:22:4:2 SHOLD=mem:150:0:1:0.5 NETCACHE=$N/t19/cache_real FEAT=0 FIX=epi:mean:0.1:touch=0.03 APP=llr:0.5:0.1:3:c APP_IMPL=py F1MAX=3000 OUTD=$N/t29/chk MEARN=1 MFAIL=1 MUNK=1)
mkdir -p chk
for a in c3t b3t; do X=""; [ $a = b3t ] && X="NUQ=0.5 NUQR=3 $TOF"
  env $E ${=X} taskpolicy -b $PY trk_r29.py t9b_l_s37 $N/t9/runs rp_$a > logs/time_$a.log 2>&1 || fail "time $a"; done
for a in c3t b3t; do echo "TIME $a trust ms/frame $(cat chk/t9b_l_s37.trk_rp_$a.jsonl | $PY -c 'import sys,json,numpy as np; x=[json.loads(l)["T"].get("tr",0) for l in sys.stdin]; print("mean %.3f p50 %.3f p95 %.3f" % (np.mean(x), np.percentile(x,50), np.percentile(x,95)))')"; done > res/time29.txt
$PY cmp29.py chk/t9b_l_s37.trk_rp_c3t.jsonl out/t9b_l_s37.trk_rp_c3c.jsonl 3000 >> res/time29.txt
$PY cmeas29.py lg 0.8 0.15 > res/cmeas29.txt 2>&1
$PY cmeas29.py lg 1.2 0.08 >> res/cmeas29.txt 2>&1
echo "Q29B DONE $(date +%T) $(grep BEST res/pick29.txt)" > logs/Q29B.DONE; cat logs/Q29B.DONE
