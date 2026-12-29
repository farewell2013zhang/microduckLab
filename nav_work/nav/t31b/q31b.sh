#!/bin/zsh
# t31b/q31b.sh: whole T31b queue (no decisions inside except the fixed rule in pick31b.py). Two lanes (A twin, B sim), at most 2 runs at once.
# A: ToF caches -> gates G1/G3 -> G2 fused-cache builder (c3r + fb60, == T24 rows) -> 7 twin arms.  B: Gsim -> 4 sim arms (E, S).
# Then fin31b/pick31b -> optional stage 2 (fb30 of TOP2, disk >= 10.5 GB) -> draws, false-blob chains, timing -> cleanup. Markers logs/Q31B.DONE|FAIL.
cd /Users/samsung-pc/MicroduckLab/nav_work/nav/t31b
PY=/Users/samsung-pc/MicroduckLab/.venvs/vision-sim/bin/python; N=/Users/samsung-pc/MicroduckLab/nav_work/nav; R=$N/t9/runs
fail() { echo "FAIL $1 $(date +%T)"; echo "$1" > logs/Q31B.FAIL; touch logs/STOP; exit 1; }
dfc() { df -h ~ | tail -1; free=$(df -g /System/Volumes/Data | tail -1 | awk '{print $4}'); [ "$free" -lt 8 ] && { echo "disk low $free GB"; return 1; }; return 0; }
rm -f logs/Q31B.DONE logs/Q31B.FAIL logs/STOP logs/lane*.ok res/gates31b*.txt
TAGS=($(for a in t9b t9f1 t9f2 t9f12; do for s in 37 39 42; do echo "${a}_l_s$s"; done; done))
EC3R=(VPY_DIR=$N/t19/vpy_t19 COAST_H=1 COAST_CONF=6 COAST_YOUNG=2 COAST_OFF=4 COAST_VDECAY=0.85 VPY_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 REALSTEP=real TRUST=ev:4:1:3:30 ACQ=gap:2:22:4:2 SHOLD=mem:150:0:1:0.5 FEAT=0 FIX=epi:mean:0.1:touch=0.03 APP=llr:0.5:0.1:3:c APP_IMPL=py)
EM3=($EC3R MEARN=1 MFAIL=1 MUNK=1)
TOF="TOFV=0.6931:0.6931:0:3"; F60="FUSE=b:0.9870:0.95"; F30="FUSE=b:0.9742:0.95"
armx() { X=$(grep "^$1|" arms31b.txt | cut -d'|' -f2); [ "$X" = "-" ] && X=""; echo "$X"; }
arms() { cut -d'|' -f1 arms31b.txt; }
simarm() { grep "^$1|" arms31b.txt | cut -d'|' -f3; }

laneA() {
  dfc || return 1
  echo "== tof caches $(date +%T)"
  for T in $TAGS; do (cd $N/t29 && $PY -c "import sys; sys.path.insert(0,'.'); import tof29; tof29.rec('$T')") || return 1; done
  echo "== G1/G3 $(date +%T)"
  typeset -A G; G=(goff "" gtof "$TOF" gnt4 "NUQ=0.5 NUQR=4" gb4 "NUQ=0.5 NUQR=4 $TOF" gm5a3 "NUQ=0.3 NUQR=5" gtm5a3 "NUQ=0.3 NUQR=5 $TOF" gd4 "NUQ=0.5 NUQR=4 NUD=1")
  typeset -A REF; REF=(goff $N/t29/out/t9b_l_s37.trk_rp_c3c.jsonl gtof $N/t29/out/t9b_l_s37.trk_rp_tof.jsonl gnt4 $N/t29/out/t9b_l_s37.trk_rp_nt4.jsonl gb4 $N/t29/out/t9b_l_s37.trk_rp_b4.jsonl gm5a3 $N/t30/out/t9b_l_s37.trk_rp_m5a3.jsonl gtm5a3 $N/t30/out/t9b_l_s37.trk_rp_tm5a3.jsonl)
  for g in goff gtof gnt4 gb4 gm5a3 gtm5a3 gd4; do
    env $EM3 NETCACHE=$N/t19/cache_real OUTD=$N/t31b/chk ${=G[$g]} $PY trk_r31b.py t9b_l_s37 $R rp_$g > logs/$g.log 2>&1 || return 1
    if [ $g = gd4 ]; then
      (cd $N/t19/truth && SRC_RUNS=$R TRK_DIR=$N/t31b/chk TRUTH=v19 $PY $N/t31b/score_h31b.py t9b_l_s37 rp_gd4 > $N/t31b/logs/sc_gd4.log 2>&1) || return 1
      $PY -c "import numpy as np; a=np.load('sc/frames_t9b_l_s37_rp_gd4_v19.npz'); b=np.load('$N/t30/sc/frames_t9b_l_s37_rp_d4_v19.npz'); d=sum(int((a[k]!=b[k]).sum()) for k in ('trk','vis','on')) if len(a['trk'])==len(b['trk']) else -1; print(f'gd4 score arrays vs t30 d4 n {len(a[\"trk\"])} diffs {d} ')" >> res/gates31b.txt
    else
      $PY cmp31b.py chk/t9b_l_s37.trk_rp_$g.jsonl ${REF[$g]} >> res/gates31b.txt
    fi
  done
  cat res/gates31b.txt; [ $(grep -c " diffs 0 " res/gates31b.txt) -eq 7 ] || { echo "G1/G3 not 0-diff"; return 1; }
  rm -f chk/*.jsonl
  echo "== G2 builder (c3r + fb60, cache miss) $(date +%T)"; dfc || return 1
  for T in $TAGS; do
    [ -f logs/STOP ] && return 1
    env $EC3R $F60 NETCACHE=$N/t31b/cache_fb60 OUTD=$N/t31b/chk $PY trk_r31b.py $T $R rp_g2 > logs/g2_$T.log 2>&1 || return 1
    $PY cmp31b.py chk/$T.trk_rp_g2.jsonl $N/t24/out/$T.trk_rp_fb60.jsonl >> res/gates31b_g2.txt; rm -f chk/$T.trk_rp_g2.jsonl
    echo "g2 $T $(date +%T)"
  done
  cat res/gates31b_g2.txt; [ $(grep -c " diffs 0 " res/gates31b_g2.txt) -eq 12 ] || { echo "G2 not 0-diff"; return 1; }
  echo "== twin arms $(date +%T)"
  for a in $(arms); do
    [ -f logs/STOP ] && return 1; dfc || return 1
    ./rp31b.sh $a "$F60 NETCACHE=$N/t31b/cache_fb60 $(armx $a)" > logs/rp_$a.out 2>&1; grep -q "RP31B $a DONE" logs/rp_$a.out || { echo "replay $a"; return 1; }
    echo "twin $a done $(date +%T)"
  done
  return 0
}

laneB() {
  export T31_TEX=$N/t31b/tex
  source $N/t31/arm_env.sh
  echo "== Gsim $(date +%T)"
  for D in simrec simreal photo style t13c; do
    Q=$($PY -c "import sys; sys.path.insert(0,'$N/t31'); import sim31; print(sim31.seqs('$D')[0])")
    for ST in E S; do
      T=${Q//\//__}_$ST
      env $E MEARN=1 MFAIL=1 MUNK=1 OUTD=$N/t31b/chk SIMSTEP=$ST $PY trk_s31b.py $Q gs > logs/gs_$T.log 2>&1 || return 1
      $PY cmp31b.py chk/$T.trk_gs.jsonl $N/t31/out/$T.trk_c3m3.jsonl >> res/gates31b_sim.txt
    done
  done
  cat res/gates31b_sim.txt; [ $(grep -c " diffs 0 " res/gates31b_sim.txt) -eq 10 ] || { echo "Gsim not 0-diff"; return 1; }
  echo "== sim arms $(date +%T)"
  for a in f60 f60m5a3 f60nt4 f60d4; do
    for ST in E S; do
      [ -f logs/STOP ] && return 1; dfc || return 1
      ./run31b.sh $a "MEARN=1 MFAIL=1 MUNK=1 $F60 NETCACHE=$N/t31b/cache_fb60s $(armx $a)" $ST > logs/run_${a}_$ST.out 2>&1
      grep -q "RUN31B $a $ST DONE" logs/run_${a}_$ST.out || { echo "sim $a $ST"; return 1; }
      echo "sim $a $ST done $(date +%T) $(tail -1 logs/run_${a}_$ST.out)"
    done
  done
  return 0
}

echo "Q31B start $(date +%T)"; dfc || fail "disk"
( laneA && touch logs/laneA.ok || touch logs/STOP ) > logs/laneA.out 2>&1 &
pa=$!
( laneB && touch logs/laneB.ok || touch logs/STOP ) > logs/laneB.out 2>&1 &
pb=$!
wait $pa; wait $pb
[ -f logs/laneA.ok ] || fail "laneA (see logs/laneA.out)"
[ -f logs/laneB.ok ] || fail "laneB (see logs/laneB.out)"
echo "== fin/pick stage 1 $(date +%T)"
A1=($(arms))
for a in $A1; do $PY fin31b.py $a $(simarm $a) > res/fin31b_$a.txt 2>&1 || fail "fin31b $a"; done
$PY pick31b.py $A1 > res/pick31b.txt 2>&1 || fail pick1; cat res/pick31b.txt
AALL=($A1); PICK=res/pick31b.txt
free=$(df -m /System/Volumes/Data | tail -1 | awk '{print $4}')
if [ "$free" -ge 10752 ]; then
  echo "== stage 2 fb30 $(date +%T) free ${free} MB"
  TOP=($(grep '^TOP2' res/pick31b.txt | cut -d' ' -f2-)); S2=(); SS2=()
  for t in $TOP; do n=${t/f60/f30}; s=$(simarm $t); s=${s/f60/f30}; echo "$n|$(grep "^$t|" arms31b.txt | cut -d'|' -f2)|$s" >> arms31b.txt; S2+=($n); [[ ${SS2[(Ie)$s]} -eq 0 ]] && SS2+=($s); done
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
