#!/bin/zsh
# t27/q27b.sh: step 2 = variants m1 m2 m3 on the 12 tuning recs (MEMLOG on, read-only), tables, rule, stop-kept, seg, timing.
cd /Users/samsung-pc/MicroduckLab/nav_work/nav/t27
PY=/Users/samsung-pc/MicroduckLab/.venvs/vision-sim/bin/python; N=/Users/samsung-pc/MicroduckLab/nav_work/nav
fail() { echo "FAIL $1 $(date +%T)" | tee logs/Q27B.FAIL; exit 1; }
dfc() { df -h ~ | tail -1; free=$(df -g ~ | tail -1 | awk '{print $4}'); [ "$free" -lt 8 ] && fail "disk low $free GB"; }
rm -f logs/Q27B.DONE logs/Q27B.FAIL; dfc
./rp27.sh m1 "MEMLOG=1 MEARN=1" > logs/rp_m1.out 2>&1 & pa=$!
./rp27.sh m2 "MEMLOG=1 MEARN=1 MFAIL=1" > logs/rp_m2.out 2>&1 & pb=$!
wait $pa; wait $pb; dfc
./rp27.sh m3 "MEMLOG=1 MEARN=1 MFAIL=1 MUNK=1" > logs/rp_m3.out 2>&1
for a in m1 m2 m3; do grep -q "RP27 $a DONE" logs/rp_$a.out || fail "replay $a"; done
$PY fin27.py c3r m1 m2 m3 > res/fin27.txt 2>&1 || fail fin
$PY pick27.py res/fin27.txt > res/pick27.txt 2>&1 || fail pick
$PY stop27.py c3r m1 m2 m3 > res/stop27.txt 2>&1 || fail stop
for a in m1 m2 m3; do echo "== $a"; $PY seg27.py $a; done > res/seg27_arms.txt 2>&1 || fail seg
for a in m1 m2 m3; do $PY mem27.py $a > res/mem27_$a.txt 2>&1; done
for a in m1 m2 m3; do echo "$a $(grep -h N27 logs/trk_*_$a.log | tr '\n' ' ')"; done > res/n27.txt
# E-core proxy timing: trust pre+post ms per frame (row T.tr), c3 vs m3, t9b_l_s37 first 3000 frames, taskpolicy -b
E=(VPY_DIR=$N/t19/vpy_t19 COAST_H=1 COAST_CONF=6 COAST_YOUNG=2 COAST_OFF=4 COAST_VDECAY=0.85 VPY_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 REALSTEP=real TRUST=ev:4:1:3:30 ACQ=gap:2:22:4:2 SHOLD=mem:150:0:1:0.5 NETCACHE=$N/t19/cache_real FEAT=0 FIX=epi:mean:0.1:touch=0.03 APP=llr:0.5:0.1:3:c APP_IMPL=py F1MAX=3000 OUTD=$N/t27/chk)
for a in c3t m3t; do X=""; [ $a = m3t ] && X="MEARN=1 MFAIL=1 MUNK=1"
  env $E ${=X} taskpolicy -b $PY trk_r27.py t9b_l_s37 $N/t9/runs rp_$a > logs/time_$a.log 2>&1 || fail "time $a"; done
for a in c3t m3t; do echo "TIME $a trust ms/frame $(cat chk/t9b_l_s37.trk_rp_$a.jsonl | $PY -c 'import sys,json,numpy as np; x=[json.loads(l)["T"].get("tr",0) for l in sys.stdin]; print("mean %.3f p50 %.3f p95 %.3f" % (np.mean(x), np.percentile(x,50), np.percentile(x,95)))')"; done > res/time27.txt
dfc
echo "Q27B DONE $(date +%T) $(grep BEST res/pick27.txt)" > logs/Q27B.DONE; cat logs/Q27B.DONE
