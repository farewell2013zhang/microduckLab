#!/bin/zsh
# t61/q61s.sh: scoring part of q61.sh (rerun: REFN was undefined in the first scoring pass -> empty dsc tables). Markers logs/Q61S.DONE | .FAIL
setopt nonomatch
N=/Users/samsung-pc/MicroduckLab/nav_work/nav; D=$N/t61; cd $D; PY=/Users/samsung-pc/MicroduckLab/.venvs/vision-sim/bin/python
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
L=logs/q61s.log; rm -f logs/Q61S.DONE logs/Q61S.FAIL
fail() { echo "FAIL $* $(date)" > logs/Q61S.FAIL; exit 1; }
TW=(t59a_l_s280 t59b_l_s281 t59c_l_s282 t59d_l_s283)
REFN=$N/t59/out/sets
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
echo "DONE $(date)" > logs/Q61S.DONE
