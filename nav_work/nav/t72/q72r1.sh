#!/bin/zsh
# identity of oos72 with VE=0,GB=0 vs T71b det on 2 sim clips + twin s283, then a VE+GB probe on twin s282+s283 into out/p1
N=/Users/samsung-pc/MicroduckLab/nav_work/nav; cd $N/t72; PY=/Users/samsung-pc/MicroduckLab/.venvs/vision-sim/bin/python
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
I=$N/t61e/out/final; X=out/repro2; rm -rf $X; mkdir -p $X
T=(vs59hld_cylinder_tile_pulsing_s303 vs59rea_boxes_tile_cardboard_s320)
P72="VE=0,GB=0" IN=$I/sim/main1/C12_S3+S4 OUT=$X/sim LOG72=$X/oos_sim.jsonl $PY oos72.py sim $T || { echo FAIL > logs/R1.FAIL; exit 1; }
$PY cmpdir72.py $X/sim $N/t71/out/det71b/sim/main1/C12_S3+S4 $T
P72="VE=0,GB=0" IN=$I/fresh59/main1/C12_S3+S4 OUT=$X/tw LOG72=$X/oos_tw.jsonl $PY oos72.py fresh59 t59d_l_s283 || { echo FAIL > logs/R1.FAIL; exit 1; }
$PY cmpdir72.py $X/tw $N/t71/out/det71b/fresh59/main1/C12_S3+S4 t59d_l_s283
X=out/p1; rm -rf $X; mkdir -p $X
IN=$I/fresh59/main1/C12_S3+S4 OUT=$X/tw LOG72=$X/oos_tw.jsonl $PY oos72.py fresh59 t59c_l_s282 t59d_l_s283 || { echo FAIL > logs/R1.FAIL; exit 1; }
echo DONE > logs/R1.DONE
