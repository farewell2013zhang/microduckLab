#!/bin/zsh
cd /Users/samsung-pc/MicroduckLab/nav_work/nav/t61; PY=/Users/samsung-pc/MicroduckLab/.venvs/vision-sim/bin/python
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
C="vs59rea_room_wood_ball_s310:0,vs59rea_boxes_tile_cardboard_s321:0"; TT=(vs59rea_room_wood_ball_s310 vs59rea_boxes_tile_cardboard_s321)
FR=100-300 nice -n 5 $PY evalrun61.py NEW+S3+S4 0 1 dY t60 y60c_l_s603 > logs/dY_S3S4.log 2>&1
for cfg in NEW+SB+S2 NEW+S1 NEW+S2; do
  CHUNKS=$C nice -n 5 $PY evalrun61.py $cfg 0 1 dA t59 $TT > logs/dA_$cfg.log 2>&1
done
for cfg in NEW+S1+S2 NEW+SB+S2 NEW+S1 NEW+S2; do for t in $TT; do echo "$cfg $t $($PY dsc61.py t59 ../t59/out/sets/sim/NEW out/sets/dA/$cfg $t)"; done; done > res/dev_dA1.txt 2>&1
echo DONE > logs/QD1.DONE
