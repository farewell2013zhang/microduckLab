#!/bin/zsh
N=/Users/samsung-pc/MicroduckLab/nav_work/nav; cd $N/t72; PY=/Users/samsung-pc/MicroduckLab/.venvs/vision-sim/bin/python
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
I=$N/t61e/out/final; X=out/p2; rm -rf $X; mkdir -p $X
( DBG72=1 IN=$I/fresh59/main1/C12_S3+S4 OUT=$X/tw LOG72=$X/oos_tw.jsonl $PY oos72.py fresh59 t59c_l_s282 t59d_l_s283 ) & a=$!
( DBG72=1 IN=$I/sim/main1/C12_S3+S4 OUT=$X/sim LOG72=$X/oos_sim.jsonl $PY oos72.py sim vs59hld_cylinder_tile_pulsing_s304 vs59pho_s9007 vs59phg_s9101 vs59hld_camo_wood_s304 ) & b=$!
wait $a; wait $b
echo DONE > logs/R2.DONE
