#!/bin/zsh
# t61/q61.sh ALLCFG: T61 FINAL queue (no tuning after the start). Two heavy slots at most.
#   jobs (claimed atomically from jobs/*.todo, 2 slots): ALLCFG (every chosen flag, OVX=0) on twin fresh t59 (fresh59, root t59) and vision-sim
#   held-out 64 seq (sim, root t59), and NEW + ALLCFG on the y61 yard (yard61, root t61); worker 0/1 each.
#   then combos (combo61: main NEW|self x extras ''|S3|S4|S3+S4), scoring (dsc61 twin/sim per set vs t59 NEW, score61 yard), drawings, videos.
# Watchdog: no new / changed file under t61 out/logs/res/draw for 40 min -> FAIL. Markers logs/Q61.DONE | logs/Q61.FAIL
setopt nonomatch
N=/Users/samsung-pc/MicroduckLab/nav_work/nav; D=$N/t61; cd $D; PY=/Users/samsung-pc/MicroduckLab/.venvs/vision-sim/bin/python
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
ALL=$1; L=logs/q61.log; rm -f logs/Q61.DONE logs/Q61.FAIL
fail() { echo "FAIL $* $(date)" >> logs/Q61.FAIL; echo "FAIL $* $(date)" >> $L; pkill -f "t61/evalrun61.py"; pkill -P $$; exit 1; }
trap '[ -f logs/Q61.DONE ] || [ -f logs/Q61.FAIL ] || { echo "FAIL unexpected exit $(date)" > logs/Q61.FAIL; pkill -f "t61/evalrun61.py"; }' EXIT
trap 'fail signal' INT TERM
avail() { df -k / | tail -1 | awk '{print int($4/1048576)}'; }
echo "queue start $(date) ALL=$ALL" >> $L; df -h / | tail -1 >> $L
[ $(avail) -lt 8 ] && fail "disk < 8 GB"
( trap - EXIT INT TERM; while sleep 300; do
    [ -f logs/Q61.DONE -o -f logs/Q61.FAIL ] && exit 0
    n=$(find $D/out/sets $D/logs $D/res $D/draw -newermt "-40 minutes" -type f 2>/dev/null | head -3 | wc -l)
    [ $n -eq 0 ] && { echo "FAIL watchdog no progress 40 min $(date)" >> logs/Q61.FAIL; pkill -f "t61/evalrun61.py"; kill $$; exit 1; }
  done ) &
WD=$!
TW=(t59a_l_s280 t59b_l_s281 t59c_l_s282 t59d_l_s283)
SIM=($(cat $N/t59/logs/simtags.txt))
Y=(y61a_l_s601 y61b_l_s602 y61c_l_s603 y61d_l_s604 y61e_l_s605 y61f_l_s606 y61g_l_s607 y61h_l_s608)
rm -rf jobs; mkdir -p jobs
# biggest first: fresh59 ALL (2 workers), sim ALL, yard NEW, yard ALL
i=0; for spec in "$ALL fresh59 t59 ${TW[*]}" "$ALL sim t59 ${SIM[*]}" "NEW yard61 t61 ${Y[*]}" "$ALL yard61 t61 ${Y[*]}"; do
  for k in 0 1; do i=$((i+1)); echo "$k $spec" > jobs/$(printf %02d $i).todo; done; done
slot() {
  while true; do
    local j=""
    for f in jobs/*.todo(N); do if mv $f ${f%.todo}.run 2>/dev/null; then j=${f%.todo}.run; break; fi; done
    [ -z "$j" ] && return 0
    [ $(avail) -lt 8 ] && { echo "disk < 8 GB" >> $L; return 1; }
    local a=($(cat $j)); local k=$a[1] cfg=$a[2] nm=$a[3] rt=$a[4]; local tags=(${a[5,-1]})
    echo "job $j $cfg $nm w$k start $(date)" >> $L
    nice -n 10 $PY $D/evalrun61.py $cfg $k 2 $nm $rt $tags > logs/ev_${nm}_${cfg}_$k.log 2>&1 || { echo "job $j failed" >> $L; return 1; }
    ls out/sets/$nm/$cfg/*.fail >/dev/null 2>&1 && { echo "chunk fail in $nm $cfg" >> $L; return 1; }
    mv $j ${j%.run}.done; echo "job $j done $(date)" >> $L
  done
}
( trap - EXIT INT TERM; slot ) & S1=$!; sleep 20
( trap - EXIT INT TERM; slot ) & S2=$!
wait $S1; r1=$?; wait $S2; r2=$?
[ $r1 = 0 -a $r2 = 0 ] || fail "eval slots r1=$r1 r2=$r2"
echo "eval done $(date)" >> $L; df -h / | tail -1 >> $L
# ---- combos (C12 = ALL main objects = NEW+S1+S2; + S3 / S4 objects added where not owned by a main object)
for nm in fresh59 sim yard61; do
  for ex in "" S3 S4 S3+S4; do $PY combo61.py self out/sets/$nm/$ALL "$ex" out/sets/$nm/C12${ex:+_$ex} >> $L 2>&1 || fail combo; done
done
echo "combos done $(date)" >> $L
# ---- scoring
typeset -A DOMT
for dom in seq held real photo_old photo_gen; do DOMT[$dom]="$(grep "^$dom " $N/t59/logs/simlist.txt | cut -d' ' -f3-)"; done
DEV2=(vs59rea_room_wood_ball_s310 vs59rea_boxes_tile_cardboard_s321)
VARS=(C12 C12_S3 C12_S4 C12_S3+S4)
mkdir -p res/sets
for v in $VARS; do
  DRAWALL=1 DRAW=draw/fresh59_$v LIST=res/sets/list_fresh59_$v.txt $PY dsc61.py t59 $REFN/fresh59/NEW out/sets/fresh59/$v $TW > res/sets/dsc_fresh59_$v.json 2>logs/dsc_fresh59_$v.err || fail "dsc fresh59 $v"
  for t in $TW; do $PY dsc61.py t59 $REFN/fresh59/NEW out/sets/fresh59/$v $t > res/sets/dsc_fresh59_${t[4]}_$v.json 2>/dev/null || fail dsc; done
  for dom in seq held real photo_old photo_gen; do
    T=(${=DOMT[$dom]})
    DRAWALL=1 DRAW=draw/sim_${dom}_$v LIST=res/sets/list_sim_${dom}_$v.txt $PY dsc61.py t59 $REFN/sim/NEW out/sets/sim/$v $T > res/sets/dsc_sim_${dom}_$v.json 2>logs/dsc_sim_${dom}_$v.err || fail "dsc sim $dom $v"
  done
  T=(${=DOMT[real]}); T2=(${T:|DEV2})
  $PY dsc61.py t59 $REFN/sim/NEW out/sets/sim/$v $T2 > res/sets/dsc_sim_realnodev_$v.json 2>/dev/null || fail dsc
  echo "dsc $v done $(date)" >> $L
done
for v in NEW $VARS; do
  CDIR=yard61 DRAW=1 $PY score61.py yard61 $v $Y > logs/score_yard61_$v.log 2>&1 || fail "score yard $v"
done
for nm in fresh59 sim yard61; do TD=$D $PY dr4.py out/sets/$nm/$ALL draw/s4_$nm $([ $nm = yard61 ] && echo yard || echo sim) 40 >> $L 2>&1 || fail dr4; done
echo "scoring done $(date)" >> $L
kill $WD 2>/dev/null
df -h / | tail -1 >> $L
echo "DONE $(date)" > logs/Q61.DONE; echo "DONE $(date)" >> $L
