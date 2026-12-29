#!/bin/zsh
# t61b/q61b.sh: T61b queue (no decisions inside). Markers logs/Q61B.DONE | logs/Q61B.FAIL. <= 2 heavy processes.
#  A dev check of the final post-filter on probe (dP) + old yard (dY) once qdev.sh is done; B final post-filter (pf61b, params frozen as in
#  dev6) on twin fresh59 (4), sim (64 seq), yard y61 (8); C combos; D scoring (dsc61b / score61b) incl. T61 'before' fobj; E types F1-F5,
#  F5 main-object light classification; F drawings + videos; G tables.
setopt nonomatch
N=/Users/samsung-pc/MicroduckLab/nav_work/nav; D=$N/t61b; cd $D; PY=/Users/samsung-pc/MicroduckLab/.venvs/vision-sim/bin/python
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
L=logs/q61b.log; rm -f logs/Q61B.DONE logs/Q61B.FAIL
fail() { echo "FAIL $* $(date)" > logs/Q61B.FAIL; echo "FAIL $* $(date)" >> $L; exit 1; }
avail() { df -k / | tail -1 | awk '{print int($4/1048576)}'; }
C=NEW+S1+S2+S3+S4+OVX=0; T61=$N/t61; REFN=$N/t59/out/sets
TW=(t59a_l_s280 t59b_l_s281 t59c_l_s282 t59d_l_s283); SIM=($(cat $N/t59/logs/simtags.txt)); Y=(y61a_l_s601 y61b_l_s602 y61c_l_s603 y61d_l_s604 y61e_l_s605 y61f_l_s606 y61g_l_s607 y61h_l_s608)
PT=(t42v_l_s217 t42v_l_s218 t42v_l_s233)
echo "queue start $(date)" >> $L
while [ ! -f logs/QDEV.DONE ]; do [ -f logs/QDEV.FAIL ] && fail qdev; sleep 60; done
[ $(avail) -lt 8 ] && fail "disk < 8 GB"
mkdir -p res/sets out/pf/final
# ---- A dev check (probe + old yard)
( OUT=out/pf/final/dP $PY pf61b.py dP $PT > logs/pf_dP.log 2>&1 ) & a1=$!
( for t in y60c_l_s603 y60f_l_s606; do OUT=out/pf/final/dY $PY pf61b.py dY $t >> logs/pf_dY.log 2>&1; done ) & a2=$!
wait $a1 || fail pf_dP; wait $a2 || fail pf_dY
for ex in S3 S4 S3+S4; do
  $PY $T61/combo61.py self out/pf/final/dP "$ex" out/pf/final/dP/C12_$ex >> $L 2>&1 || fail combo
  $PY dsc61b.py twin $T61/out/ref/probe58 out/pf/final/dP/C12_$ex $PT > res/sets/dev_dP_C12_$ex.json 2>/dev/null || fail dscdP
  $PY $T61/combo61.py self out/pf/final/dY "$ex" out/pf/final/dY/C12_$ex >> $L 2>&1 || fail combo
  TD=$N/t60 OUTD=out/pf/final/dY/C12_$ex DRAW=1 $PY score61b.py devY C12_${ex}_pf y60c_l_s603 y60f_l_s606 > logs/score_devY_$ex.log 2>&1 || fail scoredY
done
for ex in "" _S3 _S4 _S3+S4; do $PY $T61/combo61.py self out/sets/dY/$C "${ex#_}" out/sets/dY/C12$ex >> $L 2>&1; TD=$N/t60 OUTD=out/sets/dY/C12$ex $PY score61b.py devY C12${ex}_T61 y60c_l_s603 y60f_l_s606 > /dev/null 2>&1; done
echo "A dev check done $(date)" >> $L
# ---- B final post-filter (2 slots)
H1=(${SIM[1,32]}); H2=(${SIM[33,-1]})
( OUT=out/pf/final/fresh59 $PY pf61b.py fresh59 t59a_l_s280 t59c_l_s282 > logs/pf_fresh59_1.log 2>&1; OUT=out/pf/final/sim $PY pf61b.py sim $H1 > logs/pf_sim_1.log 2>&1 ) & b1=$!
( OUT=out/pf/final/fresh59 $PY pf61b.py fresh59 t59b_l_s281 t59d_l_s283 > logs/pf_fresh59_2.log 2>&1; OUT=out/pf/final/sim $PY pf61b.py sim $H2 > logs/pf_sim_2.log 2>&1; OUT=out/pf/final/yard61 $PY pf61b.py yard61 $Y > logs/pf_yard61.log 2>&1 ) & b2=$!
wait $b1 || fail pfB1; wait $b2 || fail pfB2
echo "B post-filter done $(date)" >> $L; df -h / | tail -1 >> $L
# ---- C combos
for nm in fresh59 sim yard61; do for ex in S3 S4 S3+S4; do $PY $T61/combo61.py self out/pf/final/$nm "$ex" out/pf/final/$nm/C12_$ex >> $L 2>&1 || fail combo; done; done
# ---- D scoring
typeset -A DOMT
for dom in seq held real photo_old photo_gen; do DOMT[$dom]="$(grep "^$dom " $N/t59/logs/simlist.txt | cut -d' ' -f3-)"; done
DEV2=(vs59rea_room_wood_ball_s310 vs59rea_boxes_tile_cardboard_s321)
for v in C12_S3 C12_S4 C12_S3+S4; do
  DRAWALL=1 DRAW=draw/fresh59_${v}_pf $PY dsc61b.py t59 $REFN/fresh59/NEW out/pf/final/fresh59/$v $TW > res/sets/dsc_fresh59_${v}_pf.json 2>>logs/dsc.err || fail dsc
  $PY dsc61b.py t59 $REFN/fresh59/NEW $T61/out/sets/fresh59/$v $TW > res/sets/dsc_fresh59_${v}_T61.json 2>>logs/dsc.err || fail dsc
  for t in $TW; do $PY dsc61b.py t59 $REFN/fresh59/NEW out/pf/final/fresh59/$v $t > res/sets/dsc_fresh59_${t[4]}_${v}_pf.json 2>>logs/dsc.err || fail dsc; done
  $PY dsc61b.py t59 $REFN/fresh59/NEW out/pf/final/fresh59/$v t59c_l_s282 t59d_l_s283 > res/sets/dsc_fresh59_cd_${v}_pf.json 2>>logs/dsc.err
  $PY dsc61b.py t59 $REFN/fresh59/NEW $T61/out/sets/fresh59/$v t59c_l_s282 t59d_l_s283 > res/sets/dsc_fresh59_cd_${v}_T61.json 2>>logs/dsc.err
  for dom in seq held real photo_old photo_gen; do
    T=(${=DOMT[$dom]})
    DRAWALL=1 DRAW=draw/sim_${dom}_${v}_pf $PY dsc61b.py t59 $REFN/sim/NEW out/pf/final/sim/$v $T > res/sets/dsc_sim_${dom}_${v}_pf.json 2>>logs/dsc.err || fail dsc
    $PY dsc61b.py t59 $REFN/sim/NEW $T61/out/sets/sim/$v $T > res/sets/dsc_sim_${dom}_${v}_T61.json 2>>logs/dsc.err || fail dsc
  done
  T=(${=DOMT[real]}); T2=(${T:|DEV2})
  $PY dsc61b.py t59 $REFN/sim/NEW out/pf/final/sim/$v $T2 > res/sets/dsc_sim_realnodev_${v}_pf.json 2>>logs/dsc.err || fail dsc
  OUTD=out/pf/final/yard61/$v DRAW=1 $PY score61b.py yard61 ${v}_pf $Y > logs/score_yard61_$v.log 2>&1 || fail "score yard $v"
  echo "D $v done $(date)" >> $L
done
$PY dsc61b.py t59 $REFN/fresh59/NEW $T61/out/sets/fresh59/C12 $TW > res/sets/dsc_fresh59_C12_T61.json 2>>logs/dsc.err
$PY dsc61b.py t59 $REFN/fresh59/NEW $T61/out/sets/fresh59/C12 t59c_l_s282 t59d_l_s283 > res/sets/dsc_fresh59_cd_C12_T61.json 2>>logs/dsc.err
# ---- E false types + F5
for v in C12_S3 C12_S4; do
  NMAX=6 $PY types61b.py t59 fresh59 res/sets/dsc_fresh59_${v}_T61.json res/sets/dsc_fresh59_${v}_pf.json out/pf/final/fresh59 $T61/out/sets/fresh59/$v out/pf/final/fresh59/$v draw/types_fresh59_$v > res/sets/types_fresh59_$v.json 2>>logs/types.err || fail types
  for dom in seq held real photo_old photo_gen; do
    NMAX=3 $PY types61b.py t59 sim res/sets/dsc_sim_${dom}_${v}_T61.json res/sets/dsc_sim_${dom}_${v}_pf.json out/pf/final/sim $T61/out/sets/sim/$v out/pf/final/sim/$v draw/types_sim_${dom}_$v > res/sets/types_sim_${dom}_$v.json 2>>logs/types.err || fail types
  done
done
$PY f5main.py res/sets/dsc_fresh59_C12_T61.json $T61/out/sets/fresh59/C12 fresh59 > res/sets/f5_fresh59_C12.json 2>>logs/types.err
$PY f5main.py res/sets/dsc_fresh59_C12_S3_T61.json $T61/out/sets/fresh59/C12_S3 fresh59 > res/sets/f5_fresh59_C12_S3.json 2>>logs/types.err
echo "E types done $(date)" >> $L
# ---- F videos
mkdir -p draw/videos
$PY video61b.py fresh59 t59b_l_s281 3860 3900 $T61/out/sets/fresh59/C12_S3+S4 out/pf/final/fresh59/C12_S3+S4 draw/videos/twin_s281_3860_shadowedge_T61_vs_T61b.mp4 "C12_S3+S4" >> $L 2>&1
$PY video61b.py fresh59 t59a_l_s280 595 650 $T61/out/sets/fresh59/C12_S4 out/pf/final/fresh59/C12_S4 draw/videos/twin_s280_600_S4_fastturn_T61_vs_T61b.mp4 "C12_S4" >> $L 2>&1
$PY video61b.py fresh59 t59d_l_s283 4250 4290 $T61/out/sets/fresh59/C12_S3 out/pf/final/fresh59/C12_S3 draw/videos/twin_s283_4250_unseen_T61_vs_T61b.mp4 "C12_S3" >> $L 2>&1
$PY video61b.py sim vs59rea_boxes_tile_cardboard_s321 40 120 $T61/out/sets/sim/C12_S3 out/pf/final/sim/C12_S3 draw/videos/sim_s321_boxes_S3_kept_T61_vs_T61b.mp4 "C12_S3" >> $L 2>&1
# ---- G tables
$PY tables61b.py > /dev/null 2>&1
df -h / | tail -1 >> $L
echo "DONE $(date)" > logs/Q61B.DONE; echo "DONE $(date)" >> $L
