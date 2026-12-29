#!/bin/zsh
# t34/q34.sh: T34 queue (gates -> twin arms -> long sim generation -> long base -> twin pick -> sim arms -> final pick / ana / draw / timing).
# Marker logs/Q34.DONE | logs/Q34.FAIL. Two lanes at most.
cd /Users/samsung-pc/MicroduckLab/nav_work/nav/t34
N=/Users/samsung-pc/MicroduckLab/nav_work/nav; PY=/Users/samsung-pc/MicroduckLab/.venvs/vision-sim/bin/python
export DG_PHOTO=/Users/samsung-pc/MicroduckLab/vision-sim/data/photo_tex_test/img
fail() { echo "FAIL $*"; echo "$*" > logs/Q34.FAIL; exit 1; }
disk() { free=$(df -g /System/Volumes/Data | tail -1 | awk '{print $4}'); echo "disk $free GB $(date +%T)"; [ "$free" -lt 8 ] && fail "disk low $free"; }
E=(VPY_DIR=$N/t19/vpy_t19 COAST_H=1 COAST_CONF=6 COAST_YOUNG=2 COAST_OFF=4 COAST_VDECAY=0.85 VPY_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 REALSTEP=real TRUST=ev:4:1:3:30 ACQ=gap:2:22:4:2 SHOLD=mem:150:0:1:0.5 NETCACHE=$N/t19/cache_real MEARN=1 MFAIL=1 MUNK=1 FEAT=0 FIX=epi:mean:0.1:touch=0.03 APP=llr:0.5:0.1:3:c APP_IMPL=py)
rm -f logs/Q34.DONE logs/Q34.FAIL; mkdir -p chk tex simlong; disk
typeset -A ENV
ENV=(v5 "SMEM=5 SMV=v" v10 "SMEM=10 SMV=v" v20 "SMEM=20 SMV=v" p5 "SMEM=5 SMV=p" p10 "SMEM=10 SMV=p" p20 "SMEM=20 SMV=p"
     tv5 "SMEM=5 SMV=v SMTOF=1" tv10 "SMEM=10 SMV=v SMTOF=1" tv20 "SMEM=20 SMV=v SMTOF=1" tp5 "SMEM=5 SMV=p SMTOF=1" tp10 "SMEM=10 SMV=p SMTOF=1" tp20 "SMEM=20 SMV=p SMTOF=1")
ARMS=(v5 v10 v20 p5 p10 p20 tv5 tv10 tv20 tp5 tp10 tp20)

# ---- S0 gates (all off == c3m3 rows, full length / first sequence of each sim domain E and S) + ToF caches
if [ ! -f res/gates34.txt ]; then
  env $E OUTD=$N/t34/chk $PY trk_r34.py t9b_l_s37 $N/t9/runs rp_off > logs/gate_twin.log 2>&1 || fail gate twin run
  $PY cmp34.py chk/t9b_l_s37.trk_rp_off.jsonl $N/t29/out/t9b_l_s37.trk_rp_c3c.jsonl > res/gates34.tmp
  source $N/t31/arm_env.sh
  for D in simrec simreal photo style t13c; do
    Q=$($PY -c "import sys; sys.path.insert(0,'$N/t31'); import sim31; print(sim31.seqs('$D')[0])"); T=${Q//\//__}
    for ST in E S; do
      env $E MEARN=1 MFAIL=1 MUNK=1 SIMSTEP=$ST OUTD=$N/t34/chk T31_TEX=$N/t34/tex $PY trk_s34.py $Q off > logs/gate_${T}_$ST.log 2>&1 || fail gate sim $Q
      $PY cmp34.py chk/${T}_$ST.trk_off.jsonl $N/t31/out/${T}_$ST.trk_c3m3.jsonl >> res/gates34.tmp
    done
  done
  E=(VPY_DIR=$N/t19/vpy_t19 COAST_H=1 COAST_CONF=6 COAST_YOUNG=2 COAST_OFF=4 COAST_VDECAY=0.85 VPY_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 REALSTEP=real TRUST=ev:4:1:3:30 ACQ=gap:2:22:4:2 SHOLD=mem:150:0:1:0.5 NETCACHE=$N/t19/cache_real MEARN=1 MFAIL=1 MUNK=1 FEAT=0 FIX=epi:mean:0.1:touch=0.03 APP=llr:0.5:0.1:3:c APP_IMPL=py)
  cat res/gates34.tmp
  [ $(grep -c "diffs 0 first None" res/gates34.tmp) -eq 11 ] || fail gates not 0 diffs
  mv res/gates34.tmp res/gates34.txt; echo "GATES OK $(date +%T)"
fi
$PY -c "
import sys; sys.path.insert(0,'$N/t29'); import tof29; tof29.CACHE='$N/t34/cache_tof'
for a in ('t9b','t9f1','t9f2','t9f12'):
    for s in (37,39,42): tof29.rec(f'{a}_l_s{s}')
print('tof caches ok')" || fail tof caches

# ---- S1 twin arms (2 lanes)
disk
( for A in v5 v10 v20 tv5 tv10 tv20; do ./rp34.sh $A "${ENV[$A]}" > logs/rp_$A.out 2>&1 || exit 1; done ) > logs/laneA1.out 2>&1 &
PA=$!
( for A in p5 p10 p20 tp5 tp10 tp20; do ./rp34.sh $A "${ENV[$A]}" > logs/rp_$A.out 2>&1 || exit 1; done ) > logs/laneB1.out 2>&1 &
PB=$!
wait $PA || fail twin lane A; wait $PB || fail twin lane B
echo "TWIN ARMS DONE $(date +%T)"
for A in $ARMS; do $PY fin34.py $A - > res/fin34_twin_$A.txt 2>&1 || fail fin34 twin $A; done
grep -h "twin12" res/fin34_twin_*.txt | grep -v proxies | head -40

# ---- S2 long sim sequences (2 lanes)
disk
mkdir -p simlong
( $PY gen34.py simlong 9150 9151 9152 9153 9154 9155 9156 9157 5150 5151 5152 5153 ) > logs/genA.out 2>&1 &
PA=$!
( $PY gen34.py simlong 5154 5155 5156 5157 6150 6151 6152 6153 6154 6155 6156 6157 ) > logs/genB.out 2>&1 &
PB=$!
wait $PA || fail gen A; wait $PB || fail gen B
rm -rf simlong/tex; echo "GEN DONE $(date +%T) $(ls simlong/x34_*.npz | wc -l) seqs"; du -sh simlong

# ---- S3 long base c3m3 (builds t34/cache_long)
disk
./run34.sh c3m3 "MEARN=1 MFAIL=1 MUNK=1 NETCACHE=$N/t34/cache_long" E long > logs/run_c3m3_E_long.out 2>&1 &
PA=$!
./run34.sh c3m3 "MEARN=1 MFAIL=1 MUNK=1 NETCACHE=$N/t34/cache_long" S long > logs/run_c3m3_S_long.out 2>&1 &
PB=$!
wait $PA || fail long base E; wait $PB || fail long base S

# ---- S4 sim arms chosen by the twin part of the rule
SIM=($($PY pick34.py twin $ARMS)); echo "SIM ARMS: $SIM" | tee res/simarms34.txt
for A in $SIM; do
  disk
  for ST in E S; do
    ( ./run34.sh $A "MEARN=1 MFAIL=1 MUNK=1 ${ENV[$A]}" $ST && ./run34.sh $A "MEARN=1 MFAIL=1 MUNK=1 NETCACHE=$N/t34/cache_long ${ENV[$A]}" $ST long ) > logs/run_${A}_$ST.out 2>&1 &
  done
  wait || true
  for ST in E S; do grep -q "RUN34 $A $ST DONE" logs/run_${A}_$ST.out || fail sim $A $ST; done
  $PY fin34.py $A $A > res/fin34_$A.txt 2>&1 || fail fin34 $A
done
for A in $ARMS; do [ -f res/fin34_$A.txt ] || cp res/fin34_twin_$A.txt res/fin34_$A.txt; done

# ---- S5 final pick, statistics, drawings, timing
$PY pick34.py final $ARMS > /dev/null || fail pick
cat res/pick34.txt
DR=($(grep '^DRAW' res/pick34.txt)); DA=${DR[2]}; DS=${DR[3]}
for A in $SIM; do $PY ana34.py $A $A > res/ana34_$A.txt 2>&1 || fail ana $A; done
for A in $ARMS; do [ -f res/ana34_$A.txt ] || $PY ana34.py $A > res/ana34_$A.txt 2>&1 || fail ana twin $A; done
[ -f res/ana_$DA.json ] && $PY -c "
import json; a=json.load(open('res/ana_$DS.json')); b=json.load(open('res/ana_$DA.json')); a['twin']=b['twin']; json.dump(a,open('res/ana_$DA.json','w'),default=float)"
$PY draw34.py $DA $DS 6 > res/draw34.out 2>&1 || fail draw
# E-core proxy: c3m3 vs DRAW arm, t9b_l_s37 3000 frames, background QoS
for A in off $DA; do
  X=""; [ $A != off ] && X="${ENV[$A]}"
  taskpolicy -b env $E ${=X} F1MAX=3000 OUTD=$N/t34/chk $PY trk_r34.py t9b_l_s37 $N/t9/runs time_$A > logs/time_$A.log 2>&1 || fail timing $A
done
$PY -c "
import json
for a in ('off','$DA'):
    R=[json.loads(l) for l in open('chk/t9b_l_s37.trk_time_'+a+'.jsonl')]
    tot=sum(sum(v for k,v in r['T'].items() if k!='net') for r in R)/len(R); sm=[r['T']['sm'] for r in R if 'sm' in r['T']]
    print(a,'tracker+trust+sm ms/frame (excl net cache read) %.2f'%tot, 'sm ms/net frame mean %.2f p95 %.2f'%((sum(sm)/len(sm), sorted(sm)[int(.95*len(sm))]) if sm else (0,0)))
" > res/time34.txt; cat res/time34.txt
# cleanup bulky intermediates (keep res/, draw/, sc/; rows of DRAW arm + c3m3 long kept)
rm -rf chk tex
for f in out/*.trk_*.jsonl; do case $f in *_$DA.jsonl|*_c3m3.jsonl|*_${DS}.jsonl) ;; *) rm -f $f ;; esac; done
du -sh . ; disk
echo "Q34 DONE $(date +%T)"; touch logs/Q34.DONE
