#!/bin/zsh
# t31b/q31b2.sh: resume of q31b.sh after the stage-2 FAIL (cache_fb30 dirs were not created): stage 2 fb30 + draws/chains/timing/cleanup.
# t31b/q31b.sh: whole T31b queue (no decisions inside except the fixed rule in pick31b.py). Two lanes (A twin, B sim), at most 2 runs at once.
# A: ToF caches -> gates G1/G3 -> G2 fused-cache builder (c3r + fb60, == T24 rows) -> 7 twin arms.  B: Gsim -> 4 sim arms (E, S).
# Then fin31b/pick31b -> optional stage 2 (fb30 of TOP2, disk >= 10.5 GB) -> draws, false-blob chains, timing -> cleanup. Markers logs/Q31B.DONE|FAIL.
cd /Users/samsung-pc/MicroduckLab/nav_work/nav/t31b
PY=/Users/samsung-pc/MicroduckLab/.venvs/vision-sim/bin/python; N=/Users/samsung-pc/MicroduckLab/nav_work/nav; R=$N/t9/runs
fail() { echo "FAIL $1 $(date +%T)"; echo "$1" > logs/Q31B.FAIL; touch logs/STOP; exit 1; }
dfc() { df -h ~ | tail -1; free=$(df -g /System/Volumes/Data | tail -1 | awk '{print $4}'); [ "$free" -lt 8 ] && { echo "disk low $free GB"; return 1; }; return 0; }
TAGS=($(for a in t9b t9f1 t9f2 t9f12; do for s in 37 39 42; do echo "${a}_l_s$s"; done; done))
EC3R=(VPY_DIR=$N/t19/vpy_t19 COAST_H=1 COAST_CONF=6 COAST_YOUNG=2 COAST_OFF=4 COAST_VDECAY=0.85 VPY_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 REALSTEP=real TRUST=ev:4:1:3:30 ACQ=gap:2:22:4:2 SHOLD=mem:150:0:1:0.5 FEAT=0 FIX=epi:mean:0.1:touch=0.03 APP=llr:0.5:0.1:3:c APP_IMPL=py)
EM3=($EC3R MEARN=1 MFAIL=1 MUNK=1)
TOF="TOFV=0.6931:0.6931:0:3"; F60="FUSE=b:0.9870:0.95"; F30="FUSE=b:0.9742:0.95"
armx() { X=$(grep "^$1|" arms31b.txt | cut -d'|' -f2); [ "$X" = "-" ] && X=""; echo "$X"; }
arms() { cut -d'|' -f1 arms31b.txt; }
simarm() { grep "^$1|" arms31b.txt | cut -d'|' -f3; }
rm -f logs/Q31B.DONE logs/Q31B.FAIL logs/STOP; mkdir -p cache_fb30 cache_fb30s; echo "Q31B2 resume $(date +%T)"
A1=(f60 f60tof f60m5a3 f60nt4 f60d4 f60tm5a3 f60b4); AALL=($A1); PICK=res/pick31b.txt
free=$(df -m /System/Volumes/Data | tail -1 | awk '{print $4}')
if [ "$free" -ge 10752 ]; then
  echo "== stage 2 fb30 $(date +%T) free ${free} MB"
  TOP=($(grep '^TOP2' res/pick31b.txt | cut -d' ' -f2-)); S2=(); SS2=()
  S2=(f30nt4 f30b4); SS2=(f30nt4)   # resume: lines already in arms31b.txt (TOP2 f60nt4 f60b4)
  echo "stage 2 arms $S2 sim $SS2"
  ( for a in $S2; do ./rp31b.sh $a "$F30 NETCACHE=$N/t31b/cache_fb30 $(armx $a)" > logs/rp_$a.out 2>&1; done ) &
  p2=$!
  ( export T31_TEX=$N/t31b/tex; for s in $SS2; do X=$(grep "|$s\$" arms31b.txt | head -1 | cut -d'|' -f2); [ "$X" = "-" ] && X=""; X=${X//$TOF/};
      for ST in E S; do ./run31b.sh $s "MEARN=1 MFAIL=1 MUNK=1 $F30 NETCACHE=$N/t31b/cache_fb30s $X" $ST > logs/run_${s}_$ST.out 2>&1; done; done )
  wait $p2
  for a in $S2; do grep -q "RP31B $a DONE" logs/rp_$a.out || fail "replay $a"; done
  for s in $SS2; do for ST in E S; do grep -q "RUN31B $s $ST DONE" logs/run_${s}_$ST.out || fail "sim $s $ST"; done; done
  for a in $S2; do $PY fin31b.py $a $(simarm $a) > res/fin31b_$a.txt 2>&1 || fail "fin31b $a"; done
  AALL=($A1 $S2); $PY pick31b.py $AALL > res/pick31b_all.txt 2>&1 || fail pick2; cat res/pick31b_all.txt; PICK=res/pick31b_all.txt
else
  echo "stage 2 skipped: free ${free} MB < 10752" | tee res/stage2_skipped.txt
fi
echo "== draws / chains / timing $(date +%T)"; dfc || fail disk
BEST=$(grep '^BEST' $PICK | cut -d' ' -f2); DA=$BEST; [ "$DA" = NONE ] && DA=$(grep '^MAXK3' $PICK | cut -d' ' -f2)
CDA=$N/t31b/cache_fb60; [[ $DA == f30* ]] && CDA=$N/t31b/cache_fb30
echo "BEST $BEST draw arm $DA cache $CDA"
$PY draw31b.py $DA $CDA 4 > res/draw31b.txt 2>&1 || fail draw
( $PY $N/t24/fbchain24.py Be7f $N/t19/cache_real; $PY $N/t24/fbchain24.py fb60 $N/t31b/cache_fb60; [ -d cache_fb30 ] && $PY $N/t24/fbchain24.py fb30 $N/t31b/cache_fb30 ) > res/fbchain31b.txt 2>&1 || fail fbchain
for k in 1 2; do taskpolicy -b $PY $N/t24/time24.py b:0.9870:0.95; done > res/time31b.txt 2>&1
XB=$(armx $DA); FB=$F60; [[ $DA == f30* ]] && FB=$F30
env $EM3 NETCACHE=$N/t19/cache_real OUTD=$N/t31b/chk F1MAX=3000 taskpolicy -b $PY trk_r31b.py t9b_l_s37 $R rp_tc3 > logs/time_c3.log 2>&1 || fail timec3
env $EM3 $FB NETCACHE=$CDA OUTD=$N/t31b/chk F1MAX=3000 ${=XB} taskpolicy -b $PY trk_r31b.py t9b_l_s37 $R rp_tda > logs/time_da.log 2>&1 || fail timeda
for a in tc3 tda; do echo "TIME $a ($([ $a = tda ] && echo $DA || echo c3m3)) $($PY -c "
import json,numpy as np
R=[json.loads(l)['T'] for l in open('chk/t9b_l_s37.trk_rp_$a.jsonl')]
tr=np.array([r.get('tr',0) for r in R]); tt=np.array([r.get('tr',0)+r.get('h',0)+r.get('app',0) for r in R])
print('trust ms mean %.3f p50 %.3f p95 %.3f | trk+trust+app mean %.3f p95 %.3f' % (tr.mean(), np.median(tr), np.percentile(tr,95), tt.mean(), np.percentile(tt,95)))")"; done >> res/time31b.txt
cat res/time31b.txt
echo "== cleanup $(date +%T)"
rm -f chk/*.jsonl; rm -rf tex $N/t29/cache cache_fb30 cache_fb30s
for a in $AALL; do [ "$a" = "$DA" ] && continue; rm -f out/*.trk_rp_$a.jsonl; done
du -sh . > res/du31b.txt; df -h ~ | tail -1 >> res/du31b.txt
echo "Q31B DONE $(date +%T) BEST $BEST drawn $DA" > logs/Q31B.DONE; cat logs/Q31B.DONE
