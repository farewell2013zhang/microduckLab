#!/bin/zsh
# t80/qbt.sh: boundary stage (user 2027-01-01): bt80.py old vs new visible boundaries on dev clips of every family. Marker logs/QBT.DONE / QBT.FAIL
N=/Users/samsung-pc/MicroduckLab/nav_work/nav; D=$N/t80; cd $D; PY=/Users/samsung-pc/MicroduckLab/.venvs/vision-sim/bin/python
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
R=${R:-bt1}; L=logs/qbt_$R.log; rm -f logs/QBT.DONE logs/QBT.FAIL; O=draw/$R
echo "start $(date)" > $L
for it in "sim vs59rea_boxes_tile_cardboard_s321 55 85" "sim vs59rea_room_wood_ball_s310 90 120" "fresh59 t59a_l_s280 2450 2480" "fresh59 t59b_l_s281 8500 8530" \
          "dP t42v_l_s233 2300 2330" "dP t42v_l_s217 3900 3930" "dY y60c_l_s603 700 730" "dY y60f_l_s606 700 730"; do
  set -- ${=it}
  $PY bt80.py $1 $2 $3 $4 6 $O/$2 >> $L 2>&1 || { echo "FAIL $2 $(date)" > logs/QBT.FAIL; exit 1; }
done
$PY mkbt.py $R >> $L 2>&1 || { echo "FAIL mkbt $(date)" > logs/QBT.FAIL; exit 1; }
echo "DONE $(date)" > logs/QBT.DONE
