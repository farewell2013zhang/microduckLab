#!/bin/zsh
# t63/q63f.sh CFG: T63 FINAL queue (= t62/q62f.sh with evalrun63 / T63 names) (untuned sets, no decisions inside). Markers logs/Q63F.DONE | logs/Q63F.FAIL, log logs/q63f.log.
#  A detector CFG (evalrun62, 2 slots, jobs claimed from jobs/*.todo): twin fresh s282+s283 (fin_fresh59, root t59), vision-sim 64 seq
#    (fin_sim, root t59), yard y61 (fin_yard61, root t61), probe s233 must-pass chunk (fin_dP, CHUNKS t42v_l_s233:2144, root twin)
#  B pf61e (ALLDIR) -> out/final/<set>/main1; C combo C12_S3+S4; D scoring dsc61e / score61e (T62 drawings of every wrong frame, FRJ dumps);
#  E s233 check, mktab62, runtime. <= 2 heavy processes. Watchdog: nothing new under out/logs/res/draw for 45 min -> FAIL.
setopt nonomatch
N=/Users/samsung-pc/MicroduckLab/nav_work/nav; D=$N/t63; cd $D; PY=/Users/samsung-pc/MicroduckLab/.venvs/vision-sim/bin/python; T61=$N/t61
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
CFG=$1; [ -z "$CFG" ] && exit 2
L=logs/q63f.log; rm -f logs/Q63F.DONE logs/Q63F.FAIL
fail() { echo "FAIL $* $(date)" >> logs/Q63F.FAIL; echo "FAIL $* $(date)" >> $L; pkill -f "evalrun63.py NEW.* fin_"; exit 1; }
trap 'fail signal' INT TERM
avail() { df -k / | tail -1 | awk '{print int($4/1048576)}'; }
echo "queue start $(date) CFG=$CFG" >> $L; df -h / | tail -1 >> $L; df -h /System/Volumes/Data | tail -1 >> $L
[ $(avail) -lt 8 ] && fail "disk < 8 GB"
( trap - INT TERM; while sleep 300; do
    [ -f logs/Q63F.DONE -o -f logs/Q63F.FAIL ] && exit 0
    n=$(find $D/out $D/logs $D/res $D/draw -newermt "-45 minutes" -type f 2>/dev/null | head -3 | wc -l)
    [ $n -eq 0 ] && { echo "FAIL watchdog no progress 45 min $(date)" >> logs/Q63F.FAIL; pkill -f "evalrun63.py NEW.* fin_"; pkill -f "pf61e.py"; kill $$; exit 1; }
  done ) &
TW=(t59c_l_s282 t59d_l_s283)
SIM=($(cat $N/t59/logs/simtags.txt))
Y=(y61a_l_s601 y61b_l_s602 y61c_l_s603 y61d_l_s604 y61e_l_s605 y61f_l_s606 y61g_l_s607 y61h_l_s608)
# ---- A detector
rm -rf jobs; mkdir -p jobs; i=0
for spec in "fin_fresh59 t59 ${TW[*]}" "fin_sim t59 ${SIM[*]}" "fin_yard61 t61 ${Y[*]}"; do
  for k in 0 1; do i=$((i+1)); echo "$k $spec" > jobs/$(printf %02d $i).todo; done; done
i=$((i+1)); echo "0 fin_dP twin t42v_l_s233" > jobs/$(printf %02d $i).todo
slot() {
  while true; do
    local j=""
    for f in jobs/*.todo(N); do if mv $f ${f%.todo}.run 2>/dev/null; then j=${f%.todo}.run; break; fi; done
    [ -z "$j" ] && return 0
    [ $(avail) -lt 8 ] && { echo "disk < 8 GB" >> $L; return 1; }
    local a=($(cat $j)); local k=$a[1] nm=$a[2] rt=$a[3]; local tags=(${a[4,-1]})
    echo "job $j $nm w$k start $(date)" >> $L
    if [ $nm = fin_dP ]; then
      CHUNKS=t42v_l_s233:2144 nice -n 10 $PY $D/evalrun63.py $CFG 0 1 $nm $rt $tags > logs/ev_${nm}.log 2>&1 || { echo "job $j failed" >> $L; return 1; }
    else
      nice -n 10 $PY $D/evalrun63.py $CFG $k 2 $nm $rt $tags > logs/ev_${nm}_$k.log 2>&1 || { echo "job $j failed" >> $L; return 1; }
    fi
    ls out/sets/$nm/$CFG/*.fail >/dev/null 2>&1 && { echo "chunk fail in $nm" >> $L; return 1; }
    mv $j ${j%.run}.done; echo "job $j done $(date)" >> $L
  done
}
( trap - INT TERM; slot ) & S1=$!; sleep 20
( trap - INT TERM; slot ) & S2=$!
wait $S1; r1=$?; wait $S2; r2=$?
[ $r1 = 0 -a $r2 = 0 ] || fail "eval slots r1=$r1 r2=$r2"
echo "A detector done $(date)" >> $L; df -h / | tail -1 >> $L
# ---- B post-filter (pf env frozen on dev before the detector part ends: final_pf.env, e.g. TCB=0/1; logged)
[ -f final_pf.env ] && { set -a; source ./final_pf.env; set +a; }; echo "pf env TCB=${TCB:-0} TCBA=${TCBA:-5000}" >> $L
A=out/sets; F=out/final
H1=(${SIM[1,32]}); H2=(${SIM[33,-1]})
( ALLDIR=$A/fin_fresh59/$CFG OUT=$F/fresh59 $PY pf61e.py fresh59 t59c_l_s282 > logs/pf_fin_fresh59_1.log 2>&1 && ALLDIR=$A/fin_sim/$CFG OUT=$F/sim $PY pf61e.py sim $H1 > logs/pf_fin_sim_1.log 2>&1 && ALLDIR=$A/fin_dP/$CFG OUT=$F/dP $PY pf61e.py dP t42v_l_s233 > logs/pf_fin_dP.log 2>&1 ) & b1=$!
( ALLDIR=$A/fin_fresh59/$CFG OUT=$F/fresh59 $PY pf61e.py fresh59 t59d_l_s283 > logs/pf_fin_fresh59_2.log 2>&1 && ALLDIR=$A/fin_sim/$CFG OUT=$F/sim $PY pf61e.py sim $H2 > logs/pf_fin_sim_2.log 2>&1 && ALLDIR=$A/fin_yard61/$CFG OUT=$F/yard61 $PY pf61e.py yard61 $Y > logs/pf_fin_yard61.log 2>&1 ) & b2=$!
wait $b1 || fail pfB1; wait $b2 || fail pfB2
echo "B post-filter done $(date)" >> $L
# ---- C combo
for nm in fresh59 sim yard61 dP; do $PY $T61/combo61.py self $F/$nm/main1 "S3+S4" $F/$nm/main1/C12_S3+S4 >> $L 2>&1 || fail combo; done
# ---- D scoring
REFN=$N/t59/out/sets; mkdir -p res/sets
typeset -A DOMT
for dom in seq held real photo_old photo_gen; do DOMT[$dom]="$(grep "^$dom " $N/t59/logs/simlist.txt | cut -d' ' -f3-)"; done
DEV2=(vs59rea_room_wood_ball_s310 vs59rea_boxes_tile_cardboard_s321)
V=T63_C12_S3+S4; TWD=$F/fresh59/main1/C12_S3+S4; SM=$F/sim/main1/C12_S3+S4; YD=$F/yard61/main1/C12_S3+S4
( FRJ=res/sets/frj_fresh59_cd_$V.json DRAWALL=1 DRAW=draw/fresh59cd_$V VNAME=$V $PY dsc61e.py t59 $REFN/fresh59/NEW $TWD $TW > res/sets/dsc_fresh59_cd_$V.json 2>>logs/dsc.err || exit 1
  for dom in seq held; do T=(${=DOMT[$dom]})
    FRJ=res/sets/frj_sim_${dom}_$V.json DRAWALL=1 DRAW=draw/sim_${dom}_$V VNAME=$V $PY dsc61e.py t59 $REFN/sim/NEW $SM $T > res/sets/dsc_sim_${dom}_$V.json 2>>logs/dsc.err || exit 1; done
  OUTD=$YD DRAW=1 $PY score61e.py yard61 $V $Y > logs/score_yard61_$V.log 2>&1 || exit 1 ) & d1=$!
( for dom in real photo_old photo_gen; do T=(${=DOMT[$dom]})
    FRJ=res/sets/frj_sim_${dom}_$V.json DRAWALL=1 DRAW=draw/sim_${dom}_$V VNAME=$V $PY dsc61e.py t59 $REFN/sim/NEW $SM $T > res/sets/dsc_sim_${dom}_$V.json 2>>logs/dsc.err || exit 1; done
  T=(${=DOMT[real]}); T2=(${T:|DEV2})
  FRJ=res/sets/frj_sim_realnodev_$V.json VNAME=$V $PY dsc61e.py t59 $REFN/sim/NEW $SM $T2 > res/sets/dsc_sim_realnodev_$V.json 2>>logs/dsc.err || exit 1
  LIST=res/sets/list_dP_$V.txt $PY dsc61e.py twin $T61/out/ref/probe58 $F/dP/main1/C12_S3+S4 t42v_l_s233 > res/sets/dscdev_dP_$V.json 2>>logs/dsc.err || exit 1 ) & d2=$!
wait $d1 || fail D1; wait $d2 || fail D2
echo "D scoring done $(date)" >> $L
# ---- E checks + tables
awk '$1=="t42v_l_s233" && $2>=2280 && $2<=2380' res/sets/list_dP_$V.txt > res/s233_check.txt
echo "s233 2280-2380 lines ($V): $(wc -l < res/s233_check.txt), false/spill: $(grep -c 'new=[a-z+_]*\(false\|spill\)' res/s233_check.txt)" >> $L
$PY mktab63.py > logs/mktab63.log 2>&1 || fail mktab
: > res/runtime.txt
for s in fresh59 sim yard61; do cat $F/$s/time_*.txt | awk -v s=$s '{t+=$1; n+=$5} END {printf "%s pf61e %.1f s over %d frames = %.2f ms/frame\n", s, t, n, 1000*t/n}' >> res/runtime.txt; done
grep -h "s/frame\|ms/frame\|sec" logs/ev_fin_*.log | tail -20 >> res/runtime.txt
df -h / | tail -1 >> $L
echo "DONE $(date)" > logs/Q63F.DONE; echo "DONE $(date)" >> $L
