#!/bin/zsh
# diag/m3: DUMP=1 detector on the 3 user-asked miss clips (2026-12-28)
N=/Users/samsung-pc/MicroduckLab/nav_work/nav; D=$N/t62; cd $D; PY=/Users/samsung-pc/MicroduckLab/.venvs/vision-sim/bin/python
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 DUMP=1
CFG="NEW+S1+S2+S3+S4+OVX=0+CVR"
( CHUNKS=vs59rea_hall_wood_window_s321:0,vs59seq_carpet_rolling_s300:0 $PY evalrun62.py $CFG 0 1 m3_sim t59 vs59rea_hall_wood_window_s321 vs59seq_carpet_rolling_s300 > logs/ev_m3_sim.log 2>&1 ) & a=$!
( CHUNKS=y61c_l_s603:1 $PY evalrun62.py $CFG 0 1 m3_yard t61 y61c_l_s603 > logs/ev_m3_yard.log 2>&1 ) & b=$!
wait $a; ra=$?; wait $b; rb=$?
echo "sim=$ra yard=$rb $(date)" > diag/m3/DONE
