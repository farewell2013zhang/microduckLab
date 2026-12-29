#!/bin/zsh
# t28/q28b.sh: step 2 = arms s3 s4 nt s3t on the 12 tuning recs, fin/pick/seg, E-core proxy timing. Marker logs/Q28B.DONE|FAIL.
cd /Users/samsung-pc/MicroduckLab/nav_work/nav/t28; PY=/Users/samsung-pc/MicroduckLab/.venvs/vision-sim/bin/python; N=/Users/samsung-pc/MicroduckLab/nav_work/nav
fail() { echo "FAIL $1"; touch logs/Q28B.FAIL; exit 1; }
rm -f logs/Q28B.DONE logs/Q28B.FAIL
free=$(df -g /System/Volumes/Data | tail -1 | awk '{print $4}'); [ "$free" -lt 8 ] && fail "disk $free GB"
./rp28.sh s3 "CSC=0.3" > logs/rp_s3.out 2>&1 & pa=$!
./rp28.sh s4 "CSC=0.4" > logs/rp_s4.out 2>&1
wait $pa
./rp28.sh nt "CNT=1" > logs/rp_nt.out 2>&1 & pa=$!
./rp28.sh s3t "CSC=0.3 CNT=1" > logs/rp_s3t.out 2>&1
wait $pa
for a in s3 s4 nt s3t; do grep -q "RP28 $a DONE" logs/rp_$a.out || fail "replay $a"; done
$PY fin28.py c3c s3 s4 nt s3t > res/fin28.txt 2>&1 || fail fin
$PY pick28.py res/fin28.txt > res/pick28.txt 2>&1 || fail pick
for a in c3c s3 s4 nt s3t; do echo "== $a"; $PY seg28.py $a; done > res/seg28_arms.txt 2>&1 || fail seg
for a in s3 s4 nt s3t; do echo "$a $(grep -h N28 logs/trk_*_$a.log | tr '\n' ' ')"; done > res/n28.txt
E=(VPY_DIR=$N/t19/vpy_t19 COAST_H=1 COAST_CONF=6 COAST_YOUNG=2 COAST_OFF=4 COAST_VDECAY=0.85 VPY_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 REALSTEP=real TRUST=ev:4:1:3:30 ACQ=gap:2:22:4:2 SHOLD=mem:150:0:1:0.5 NETCACHE=$N/t19/cache_real FEAT=0 FIX=epi:mean:0.1:touch=0.03 APP=llr:0.5:0.1:3:c APP_IMPL=py F1MAX=3000 OUTD=$N/t28/chk MEARN=1 MFAIL=1 MUNK=1)
for a in c3t s3tt; do X=""; [ $a = s3tt ] && X="CSC=0.3 CNT=1"
  env $E ${=X} taskpolicy -b $PY trk_r28.py t9b_l_s37 $N/t9/runs rp_$a > logs/time_$a.log 2>&1 || fail "time $a"; done
for a in c3t s3tt; do echo "TIME $a trust ms/frame $(cat chk/t9b_l_s37.trk_rp_$a.jsonl | $PY -c 'import sys,json,numpy as np; x=[json.loads(l)["T"].get("tr",0) for l in sys.stdin]; print("mean %.3f p50 %.3f p95 %.3f" % (np.mean(x), np.percentile(x,50), np.percentile(x,95)))')"; done > res/time28.txt
echo "Q28B DONE $(date +%T) $(grep BEST res/pick28.txt)" > logs/Q28B.DONE; cat logs/Q28B.DONE
