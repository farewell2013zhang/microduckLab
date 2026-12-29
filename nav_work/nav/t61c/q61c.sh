#!/bin/zsh
# t61c/q61c.sh: T61c final queue (no decisions inside; params frozen after dev). Markers logs/Q61C.DONE | logs/Q61C.FAIL, log logs/q61c.log.
#  B pf61c on twin fresh59 (4), sim (64), yard y61 (8) -> out/final/<set>/{main0,main1}; C combos C12_S3 / C12_S4 / C12_S3+S4 x main0/1;
#  D scoring (dsc61b twin/sim per set + domain, score61b yard) with drawings of every wrong frame; must-pass s233 2280-2380 (probe dP);
#  E videos; F tables. <= 2 heavy processes.
setopt nonomatch
N=/Users/samsung-pc/MicroduckLab/nav_work/nav; D=$N/t61c; cd $D; PY=/Users/samsung-pc/MicroduckLab/.venvs/vision-sim/bin/python; T61=$N/t61
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
L=logs/q61c.log; rm -f logs/Q61C.DONE logs/Q61C.FAIL
fail() { echo "FAIL $* $(date)" > logs/Q61C.FAIL; echo "FAIL $* $(date)" >> $L; exit 1; }
avail() { df -k / | tail -1 | awk '{print int($4/1048576)}'; }
REFN=$N/t59/out/sets; F=out/final
TW=(t59a_l_s280 t59b_l_s281 t59c_l_s282 t59d_l_s283); SIM=($(cat $N/t59/logs/simtags.txt)); Y=(y61a_l_s601 y61b_l_s602 y61c_l_s603 y61d_l_s604 y61e_l_s605 y61f_l_s606 y61g_l_s607 y61h_l_s608)
PT=(t42v_l_s217 t42v_l_s218 t42v_l_s233)
echo "queue start $(date) MAINFR=$MAINFR" >> $L
[ $(avail) -lt 8 ] && fail "disk < 8 GB"
# ---- B post-filter (2 slots)
H1=(${SIM[1,32]}); H2=(${SIM[33,-1]})
( OUT=$F/fresh59 $PY pf61c.py fresh59 t59a_l_s280 t59c_l_s282 > logs/pf_fresh59_1.log 2>&1 && OUT=$F/sim $PY pf61c.py sim $H1 > logs/pf_sim_1.log 2>&1 && OUT=$F/dP $PY pf61c.py dP $PT > logs/pf_dP.log 2>&1 ) & b1=$!
( OUT=$F/fresh59 $PY pf61c.py fresh59 t59b_l_s281 t59d_l_s283 > logs/pf_fresh59_2.log 2>&1 && OUT=$F/sim $PY pf61c.py sim $H2 > logs/pf_sim_2.log 2>&1 && OUT=$F/yard61 $PY pf61c.py yard61 $Y > logs/pf_yard61.log 2>&1 ) & b2=$!
wait $b1 || fail pfB1; wait $b2 || fail pfB2
echo "B post-filter done $(date)" >> $L; df -h / | tail -1 >> $L
# ---- C combos
for nm in fresh59 sim yard61 dP; do for mm in main0 main1; do for ex in S3 S4 S3+S4; do
  $PY $T61/combo61.py self $F/$nm/$mm "$ex" $F/$nm/$mm/C12_$ex >> $L 2>&1 || fail combo; done; done; done
# ---- D scoring (variant name V = C12_<ex>_m<0|1>)
typeset -A DOMT
for dom in seq held real photo_old photo_gen; do DOMT[$dom]="$(grep "^$dom " $N/t59/logs/simlist.txt | cut -d' ' -f3-)"; done
DEV2=(vs59rea_room_wood_ball_s310 vs59rea_boxes_tile_cardboard_s321)
for mm in main1 main0; do for ex in S3 S4 S3+S4; do
  V=C12_${ex}_m${mm[-1]}; DIR=$F/fresh59/$mm/C12_$ex
  DRAWALL=1 DRAW=draw/fresh59cd_$V $PY dsc61b.py t59 $REFN/fresh59/NEW $DIR t59c_l_s282 t59d_l_s283 > res/sets/dsc_fresh59_cd_$V.json 2>>logs/dsc.err || fail dsc
  DRAWALL=1 DRAW=draw/fresh59ab_$V $PY dsc61b.py t59 $REFN/fresh59/NEW $DIR t59a_l_s280 t59b_l_s281 > res/sets/dsc_fresh59_ab_$V.json 2>>logs/dsc.err || fail dsc
  for t in $TW; do $PY dsc61b.py t59 $REFN/fresh59/NEW $DIR $t > res/sets/dsc_fresh59_${t[4]}_$V.json 2>>logs/dsc.err || fail dsc; done
  for dom in seq held real photo_old photo_gen; do
    T=(${=DOMT[$dom]})
    DRAWALL=1 DRAW=draw/sim_${dom}_$V $PY dsc61b.py t59 $REFN/sim/NEW $F/sim/$mm/C12_$ex $T > res/sets/dsc_sim_${dom}_$V.json 2>>logs/dsc.err || fail dsc
  done
  T=(${=DOMT[real]}); T2=(${T:|DEV2})
  $PY dsc61b.py t59 $REFN/sim/NEW $F/sim/$mm/C12_$ex $T2 > res/sets/dsc_sim_realnodev_$V.json 2>>logs/dsc.err || fail dsc
  OUTD=$F/yard61/$mm/C12_$ex DRAW=1 $PY score61b.py yard61 $V $Y > logs/score_yard61_$V.log 2>&1 || fail "score yard $V"
  LIST=res/sets/list_dP_$V.txt $PY dsc61b.py twin $T61/out/ref/probe58 $F/dP/$mm/C12_$ex $PT > res/sets/dscdev_dP_$V.json 2>>logs/dsc.err || fail dscdP
  echo "D $V done $(date)" >> $L
done; done
# ---- E videos (before = T61b C12 variant + pf61b, after = T61c)
mkdir -p draw/videos; TB=$N/t61b/out/pf/final
$PY video61c.py fresh59 t59d_l_s283 2596 2616 $TB/fresh59/C12_S3 $F/fresh59/main1/C12_S3 draw/videos/twin_s283_2600_glued_box_corner_T61b_vs_T61c.mp4 "T61b C12_S3+pf" "T61c C12_S3 m1" >> $L 2>&1
$PY video61c.py yard61 y61c_l_s603 1160 1180 $TB/yard61/C12_S3 $F/yard61/main1/C12_S3 draw/videos/yard_y61c_1160_small_bird_T61b_vs_T61c.mp4 "T61b C12_S3+pf" "T61c C12_S3 m1" >> $L 2>&1
$PY video61c.py yard61 y61a_l_s601 610 640 $TB/yard61/C12_S3 $F/yard61/main1/C12_S3 draw/videos/yard_y61a_610_animal_T61b_vs_T61c.mp4 "T61b C12_S3+pf" "T61c C12_S3 m1" >> $L 2>&1
$PY video61c.py yard61 y61a_l_s601 115 180 $TB/yard61/C12_S4 $F/yard61/main1/C12_S4 draw/videos/yard_y61a_115_patio_light_S4_T61b_vs_T61c.mp4 "T61b C12_S4+pf" "T61c C12_S4 m1" >> $L 2>&1
$PY video61c.py fresh59 t59c_l_s282 9955 9980 $F/fresh59/main0/C12_S3 $F/fresh59/main1/C12_S3 draw/videos/twin_s282_9960_shadowmap_main_filter_off_vs_on.mp4 "T61c main filter OFF" "T61c main filter ON" >> $L 2>&1
$PY video61c.py fresh59 t59c_l_s282 2805 2825 $F/fresh59/main0/C12_S3 $F/fresh59/main1/C12_S3 draw/videos/twin_s282_2810_carpet_edge_main_filter_off_vs_on.mp4 "T61c main filter OFF" "T61c main filter ON" >> $L 2>&1
# ---- F tables + runtime
$PY tables61b.py > /dev/null 2>&1
for s in fresh59 sim yard61; do cat $F/$s/time_*.txt | awk -v s=$s '{t+=$1; m+=$4; n+=$5} END {printf "%s pf61c %.1f s total (main %.1f s) over %d frames = %.2f ms/frame\n", s, t, m, n, 1000*t/n}' >> res/runtime.txt; done
df -h / | tail -1 >> $L
echo "DONE $(date)" > logs/Q61C.DONE; echo "DONE $(date)" >> $L
