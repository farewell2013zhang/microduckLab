#!/bin/zsh
# t35/q35b.sh: T35 queue round 2 (additive arms EHV=1/2; round-1 replace arms kept for the final table) (sim gates -> twin arms -> twin pick -> sim arms (5 domains + long, E||S) -> final pick / tables / drawings / timing / cleanup).
# Marker logs/Q35B.DONE | logs/Q35B.FAIL. Two lanes at most.
cd /Users/samsung-pc/MicroduckLab/nav_work/nav/t35
N=/Users/samsung-pc/MicroduckLab/nav_work/nav; PY=/Users/samsung-pc/MicroduckLab/.venvs/vision-sim/bin/python
export DG_PHOTO=/Users/samsung-pc/MicroduckLab/vision-sim/data/photo_tex_test/img
fail() { echo "FAIL $*"; echo "$*" > logs/Q35B.FAIL; exit 1; }
disk() { free=$(df -g /System/Volumes/Data | tail -1 | awk '{print $4}'); echo "disk $free GB $(date +%T)"; [ "$free" -lt 8 ] && fail "disk low $free"; }
rm -f logs/Q35B.DONE logs/Q35B.FAIL; mkdir -p chk tex res draw sc/out out logs; disk
typeset -A ENV
ENV=(P20 "EH=p EHD=20" P20g "EH=p:15 EHD=20" E45 "EH=e:0.45 EHD=20" E6 "EH=e:0.6 EHD=20" E45n "EH=e:0.45 EHD=0" E45g "EH=e:0.45:15 EHD=20"
     PA "EH=p EHV=1 EHD=0" PAd "EH=p EHV=1 EHD=20" EA "EH=e:0.45 EHV=1 EHD=0" EV "EH=e:0.45 EHV=2 EHD=0" EVd "EH=e:0.45 EHV=2 EHD=20" EVg "EH=e:0.45:15 EHV=2 EHD=0" EV6 "EH=e:0.6 EHV=2 EHD=0")
ARMS=(PA PAd EA EV EVd EVg EV6); ALL=(P20 P20g E45 E6 E45n E45g PA PAd EA EV EVd EVg EV6)

# ---- S0 sim gates (EH off == c3m3 rows: first sequence of each of the 5 domains + long, E and S); twin gate done by hand (res/gate_twin.txt)
if [ ! -f res/gates35.txt ]; then
  source $N/t31/arm_env.sh
  : > res/gates35.tmp
  for D in simrec simreal photo style t13c long; do
    Q=$($PY -c "import sys; sys.path.insert(0,'$N/t31'); import sim31; sys.path.insert(0,'$N/t34'); import sim34; print(sim31.seqs('$D')[0])"); T=${Q//\//__}
    NC=""; BD=$N/t31/out; [ $D = long ] && { NC="NETCACHE=$N/t34/cache_long"; BD=$N/t34/out; }
    for ST in E S; do
      env $E MEARN=1 MFAIL=1 MUNK=1 ${=NC} SIMSTEP=$ST OUTD=$N/t35/chk T31_TEX=$N/t35/tex $PY trk_s35.py $Q off > logs/gate_${T}_$ST.log 2>&1 || fail gate sim $Q
      $PY $N/t34/cmp34.py chk/${T}_$ST.trk_off.jsonl $BD/${T}_$ST.trk_c3m3.jsonl >> res/gates35.tmp
    done
  done
  cat res/gates35.tmp
  [ $(grep -c "diffs 0 first None" res/gates35.tmp) -eq 12 ] || fail gates not 0 diffs
  mv res/gates35.tmp res/gates35.txt; echo "GATES OK $(date +%T)"
fi

# ---- S1 twin arms (2 lanes)
disk
( for A in PA EA EVd EV6; do ./rp35.sh $A "${ENV[$A]}" > logs/rp_$A.out 2>&1 || exit 1; done ) > logs/laneA1.out 2>&1 &
PA=$!
( for A in PAd EV EVg; do ./rp35.sh $A "${ENV[$A]}" > logs/rp_$A.out 2>&1 || exit 1; done ) > logs/laneB1.out 2>&1 &
PB=$!
wait $PA || fail twin lane A; wait $PB || fail twin lane B
echo "TWIN ARMS DONE $(date +%T)"
for A in $ARMS; do $PY fin35.py $A - > res/fin35_twin_$A.txt 2>&1 || fail fin35 twin $A; done
grep -h "twin12 |" res/fin35_twin_*.txt | head -20
for A in $ARMS; do $PY ehq35.py $A > res/ehq35_$A.txt 2>&1; $PY stop35.py $A > res/stop35_$A.txt 2>&1; done

# ---- S2 sim arms chosen by the twin part of the rule
SIM=($($PY pick35.py twin $ARMS)); echo "SIM ARMS: $SIM" | tee res/simarms35.txt
for A in $SIM; do
  disk
  for ST in E S; do
    ( ./run35.sh $A "MEARN=1 MFAIL=1 MUNK=1 ${ENV[$A]}" $ST && ./run35.sh $A "MEARN=1 MFAIL=1 MUNK=1 NETCACHE=$N/t34/cache_long ${ENV[$A]}" $ST long ) > logs/run_${A}_$ST.out 2>&1 &
  done
  wait || true
  for ST in E S; do [ $(grep -c "RUN35 $A $ST DONE" logs/run_${A}_$ST.out) -eq 2 ] || fail sim $A $ST; done
  $PY fin35.py $A $A > res/fin35_$A.txt 2>&1 || fail fin35 $A
  rm -f out/*__*_${A}.jsonl out/*__*.eh_${A}.jsonl   # sim rows (scores kept in sc/)
done
for A in $ALL; do [ -f res/fin35_$A.txt ] || cp res/fin35_twin_$A.txt res/fin35_$A.txt; done

# ---- S3 final pick, tables, drawings, timing
$PY pick35.py final $ALL > /dev/null || fail pick
cat res/pick35.txt
DA=$(grep '^DRAW' res/pick35.txt | awk '{print $2}')
for K in lost ehwrong gain; do $PY draw35.py $DA $K 6 >> res/draw35_$DA.txt 2>&1 || fail draw $K; done
E=(VPY_DIR=$N/t19/vpy_t19 COAST_H=1 COAST_CONF=6 COAST_YOUNG=2 COAST_OFF=4 COAST_VDECAY=0.85 VPY_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 REALSTEP=real TRUST=ev:4:1:3:30 ACQ=gap:2:22:4:2 SHOLD=mem:150:0:1:0.5 NETCACHE=$N/t19/cache_real MEARN=1 MFAIL=1 MUNK=1 FEAT=0 FIX=epi:mean:0.1:touch=0.03 APP=llr:0.5:0.1:3:c APP_IMPL=py)
for A in off $DA; do
  X=""; [ $A != off ] && X="${ENV[$A]}"
  taskpolicy -b env $E ${=X} OUTD=$N/t35/chk $PY trk_r35.py t9f2_l_s42 $N/t9/runs time_$A > logs/time_$A.log 2>&1 || fail timing $A
done
$PY -c "
import json, numpy as np
for a in ('off','$DA'):
    R=[json.loads(l) for l in open('chk/t9f2_l_s42.trk_time_'+a+'.jsonl')]
    tot=np.array([sum(v for k,v in r['T'].items() if k!='net') for r in R]); eh=np.array([r['T'].get('eh',0) for r in R])
    h=np.array([isinstance(r.get('tr'),list) and 'eh' in r['tr'] for r in R])
    print(a,'E-core t9f2_l_s42 %d frames: tracker+trust+eh ms/frame mean %.2f | eh mean %.3f p95 %.3f | eh in hold frames (n %d) mean %.2f p95 %.2f max %.2f'%(len(R),tot.mean(),eh.mean(),np.percentile(eh,95),h.sum(),eh[h].mean() if h.any() else 0,np.percentile(eh[h],95) if h.any() else 0,eh[h].max() if h.any() else 0))
" > res/time35.txt; cat res/time35.txt
rm -rf chk tex
du -sh . ; disk
echo "Q35B DONE $(date +%T)"; touch logs/Q35B.DONE
