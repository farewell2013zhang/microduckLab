#!/bin/zsh
# t61d/q61d.sh: T61d final queue (no decisions inside; params frozen after dev). Markers logs/Q61D.DONE | logs/Q61D.FAIL, log logs/q61d.log.
#  B pf61d (main1 only) on twin s282+s283 (untuned), sim (64), yard y61 (8), probe dP (s233 must-pass) -> out/final/<set>/main1
#  C combos C12_S3 / C12_S4 / C12_S3+S4; D scoring with dsc61d / score61d (own-shadow class) of T61d variants (drawings of every wrong
#  frame) and re-scoring of T61c C12_S3_m1 and T61b C12_S3+pf (NEW = ref in every json); E videos; F tables + runtime. <= 2 heavy processes.
setopt nonomatch
N=/Users/samsung-pc/MicroduckLab/nav_work/nav; D=$N/t61d; cd $D; PY=/Users/samsung-pc/MicroduckLab/.venvs/vision-sim/bin/python; T61=$N/t61
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
L=logs/q61d.log; rm -f logs/Q61D.DONE logs/Q61D.FAIL
fail() { echo "FAIL $* $(date)" > logs/Q61D.FAIL; echo "FAIL $* $(date)" >> $L; exit 1; }
avail() { df -k / | tail -1 | awk '{print int($4/1048576)}'; }
REFN=$N/t59/out/sets; F=out/final; TC=$N/t61c/out/final; TB=$N/t61b/out/pf/final
SIM=($(cat $N/t59/logs/simtags.txt)); Y=(y61a_l_s601 y61b_l_s602 y61c_l_s603 y61d_l_s604 y61e_l_s605 y61f_l_s606 y61g_l_s607 y61h_l_s608)
PT=(t42v_l_s217 t42v_l_s218 t42v_l_s233)
echo "queue start $(date) PF=${PF:-default} SBNB=${SBNB:-old}" >> $L
[ $(avail) -lt 8 ] && fail "disk < 8 GB"
mkdir -p res/sets
# ---- B post-filter (2 slots)
H1=(${SIM[1,32]}); H2=(${SIM[33,-1]})
( OUT=$F/fresh59 $PY pf61d.py fresh59 t59c_l_s282 > logs/pf_fresh59_1.log 2>&1 && OUT=$F/sim $PY pf61d.py sim $H1 > logs/pf_sim_1.log 2>&1 && OUT=$F/dP $PY pf61d.py dP $PT > logs/pf_dP.log 2>&1 ) & b1=$!
( OUT=$F/fresh59 $PY pf61d.py fresh59 t59d_l_s283 > logs/pf_fresh59_2.log 2>&1 && OUT=$F/sim $PY pf61d.py sim $H2 > logs/pf_sim_2.log 2>&1 && OUT=$F/yard61 $PY pf61d.py yard61 $Y > logs/pf_yard61.log 2>&1 ) & b2=$!
wait $b1 || fail pfB1; wait $b2 || fail pfB2
echo "B post-filter done $(date)" >> $L; df -h / | tail -1 >> $L
# ---- C combos
for nm in fresh59 sim yard61 dP; do for ex in S3 S4 S3+S4; do
  $PY $T61/combo61.py self $F/$nm/main1 "$ex" $F/$nm/main1/C12_$ex >> $L 2>&1 || fail combo; done; done
# ---- D scoring
typeset -A DOMT
for dom in seq held real photo_old photo_gen; do DOMT[$dom]="$(grep "^$dom " $N/t59/logs/simlist.txt | cut -d' ' -f3-)"; done
DEV2=(vs59rea_room_wood_ball_s310 vs59rea_boxes_tile_cardboard_s321)
score_one() {  # V TWDIR SIMDIR YARDDIR DRAW(0/1)
  V=$1; TW=$2; SM=$3; YD=$4; DR=$5; dr() { [ $DR = 1 ] && echo "draw/$1_$V" || echo ""; }
  DRAWALL=1 DRAW=$(dr fresh59cd) VNAME=$V $PY dsc61d.py t59 $REFN/fresh59/NEW $TW t59c_l_s282 t59d_l_s283 > res/sets/dsc_fresh59_cd_$V.json 2>>logs/dsc.err || return 1
  for dom in seq held real photo_old photo_gen; do
    T=(${=DOMT[$dom]})
    DRAWALL=1 DRAW=$(dr sim_$dom) VNAME=$V $PY dsc61d.py t59 $REFN/sim/NEW $SM $T > res/sets/dsc_sim_${dom}_$V.json 2>>logs/dsc.err || return 1
  done
  T=(${=DOMT[real]}); T2=(${T:|DEV2})
  VNAME=$V $PY dsc61d.py t59 $REFN/sim/NEW $SM $T2 > res/sets/dsc_sim_realnodev_$V.json 2>>logs/dsc.err || return 1
  OUTD=$YD DRAW=$DR $PY score61d.py yard61 $V $Y > logs/score_yard61_$V.log 2>&1 || return 1
  echo "D $V done $(date)" >> $L
}
( for ex in S3 S3+S4; do score_one T61d_C12_$ex $F/fresh59/main1/C12_$ex $F/sim/main1/C12_$ex $F/yard61/main1/C12_$ex 1 || exit 1; done
  LIST=res/sets/list_dP_T61d_C12_S3.txt $PY dsc61d.py twin $T61/out/ref/probe58 $F/dP/main1/C12_S3 $PT > res/sets/dscdev_dP_T61d_C12_S3.json 2>>logs/dsc.err || exit 1
  LIST=res/sets/list_dP_T61d_C12_S3+S4.txt $PY dsc61d.py twin $T61/out/ref/probe58 $F/dP/main1/C12_S3+S4 $PT > res/sets/dscdev_dP_T61d_C12_S3+S4.json 2>>logs/dsc.err || exit 1 ) & d1=$!
( score_one T61d_C12_S4 $F/fresh59/main1/C12_S4 $F/sim/main1/C12_S4 $F/yard61/main1/C12_S4 1 || exit 1
  score_one T61c_C12_S3_m1 $TC/fresh59/main1/C12_S3 $TC/sim/main1/C12_S3 $TC/yard61/main1/C12_S3 0 || exit 1
  score_one T61b_C12_S3_pf $TB/fresh59/C12_S3 $TB/sim/C12_S3 $TB/yard61/C12_S3 0 || exit 1
  OUTD=$N/t61/out/sets/yard61/NEW $PY score61d.py yard61 NEW $Y > logs/score_yard61_NEW.log 2>&1 || exit 1 ) & d2=$!
wait $d1 || fail D1; wait $d2 || fail D2
grep "t42v_l_s233 \(22[89][0-9]\|23[0-8][0-9]\) " res/sets/list_dP_T61d_C12_S3.txt | awk '$2>=2280 && $2<=2380' > res/s233_check.txt
echo "s233 2280-2380 lines (C12_S3): $(wc -l < res/s233_check.txt), false/spill: $(grep -c 'new=[a-z+_]*\(false\|spill\)' res/s233_check.txt)" >> $L
# ---- E videos (before = T61c C12_S3 m1, after = T61d)
mkdir -p draw/videos
$PY video61d.py fresh59 t59c_l_s282 6250 6280 $TC/fresh59/main1/C12_S3 $F/fresh59/main1/C12_S3 draw/videos/twin_s282_6250_carpet_shadow_edge_T61c_vs_T61d.mp4 "T61c C12_S3 m1" "T61d C12_S3" >> $L 2>&1
$PY video61d.py fresh59 t59c_l_s282 9955 9980 $TC/fresh59/main1/C12_S3 $F/fresh59/main1/C12_S3 draw/videos/twin_s282_9955_cylinder_staircase_T61c_vs_T61d.mp4 "T61c C12_S3 m1" "T61d C12_S3" >> $L 2>&1
$PY video61d.py sim vs59hld_rival_on_wood_s303 96 116 $TC/sim/main1/C12_S3 $F/sim/main1/C12_S3 draw/videos/sim_rival_on_wood_s303_own_shadow_T61c_vs_T61d.mp4 "T61c C12_S3 m1" "T61d C12_S3" >> $L 2>&1
$PY video61d.py yard61 y61a_l_s601 610 640 $TC/yard61/main1/C12_S3 $F/yard61/main1/C12_S3 draw/videos/yard_y61a_610_animal_T61c_vs_T61d.mp4 "T61c C12_S3 m1" "T61d C12_S3" >> $L 2>&1
# ---- F tables + runtime
$PY mktab61d.py > /dev/null 2>&1 || fail mktab
: > res/runtime.txt
for s in fresh59 sim yard61; do cat $F/$s/time_*.txt | awk -v s=$s '{t+=$1; m+=$4; n+=$5} END {printf "%s pf61d %.1f s total (main %.1f s) over %d frames = %.2f ms/frame\n", s, t, m, n, 1000*t/n}' >> res/runtime.txt
  PAT="time_*.txt"; [ $s = fresh59 ] && PAT="time_t59[cd]_*.txt"
  cat $TC/$s/${~PAT} | awk -v s=$s '{t+=$1; n+=$5} END {printf "%s pf61c (T61c, same tags) %.1f s over %d frames = %.2f ms/frame\n", s, t, n, 1000*t/n}' >> res/runtime.txt; done
df -h / | tail -1 >> $L
echo "DONE $(date)" > logs/Q61D.DONE; echo "DONE $(date)" >> $L
