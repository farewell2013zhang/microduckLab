#!/bin/zsh
# t80/qbt5.sh: bt5 boundary drawings (bnd80 V5) on the bt4 clips + case crops. Marker logs/QBT5.DONE / QBT5.FAIL
N=/Users/samsung-pc/MicroduckLab/nav_work/nav; D=$N/t80; cd $D; PY=/Users/samsung-pc/MicroduckLab/.venvs/vision-sim/bin/python
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 PYTHONWARNINGS=ignore
R=bt5; L=logs/qbt_$R.log; rm -f logs/QBT5.DONE logs/QBT5.FAIL; O=draw/$R
echo "start $(date)" > $L
BNDP=V5=0 $PY dg80.py dP t42v_l_s233 2306 draw/diag/case_old.pkl >> $L 2>&1 || { echo "FAIL dg old" > logs/QBT5.FAIL; exit 1; }
$PY dg80.py dP t42v_l_s233 2306 draw/diag/case_new.pkl >> $L 2>&1 || { echo "FAIL dg new" > logs/QBT5.FAIL; exit 1; }
$PY cases80.py draw/diag/case_old.pkl draw/diag/case_new.pkl $O/cases >> $L 2>&1 || { echo "FAIL cases" > logs/QBT5.FAIL; exit 1; }
for it in "sim vs59rea_boxes_tile_cardboard_s321 55 85" "sim vs59rea_room_wood_ball_s310 90 120" "fresh59 t59a_l_s280 2450 2480" "fresh59 t59b_l_s281 8500 8530" \
          "dP t42v_l_s233 2300 2330" "dP t42v_l_s217 3900 3930" "dY y60c_l_s603 700 730" "dY y60f_l_s606 700 730"; do
  set -- ${=it}
  $PY bt80.py $1 $2 $3 $4 6 $O/$2 >> $L 2>&1 || { echo "FAIL $2 $(date)" > logs/QBT5.FAIL; exit 1; }
done
$PY mkbt.py $R >> $L 2>&1 || { echo "FAIL mkbt $(date)" > logs/QBT5.FAIL; exit 1; }
echo "DONE $(date)" > logs/QBT5.DONE
