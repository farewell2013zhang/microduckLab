#!/bin/bash
# T52 probes (iteration 1): s233 must-pass window, 2 leak windows, 2 user clips; then error videos
cd /Users/samsung-pc/MicroduckLab/nav_work/nav/t52; PY=/Users/samsung-pc/MicroduckLab/.venvs/vision-sim/bin/python; L=logs; rm -f $L/QP1.DONE $L/QP1.FAIL
df -h / | tail -1 > $L/qp1.df
( nice -n 19 $PY probe52.py rug1 t42v_l_s233 2280 2380 > $L/qp1_a.out 2>&1 && nice -n 19 $PY probe52.py c1_1 t42v_l_s218 2612 2678 >> $L/qp1_a.out 2>&1 && nice -n 19 $PY probe52.py c2_1 t42v_l_s218 7278 7353 >> $L/qp1_a.out 2>&1 ) & P1=$!
( nice -n 19 $PY probe52.py b218_1 t42v_l_s218 6250 6300 > $L/qp1_b.out 2>&1 && nice -n 19 $PY probe52.py b217_1 t42v_l_s217 7440 7500 >> $L/qp1_b.out 2>&1 ) & P2=$!
wait $P1 || { touch $L/QP1.FAIL; exit 1; }; wait $P2 || { touch $L/QP1.FAIL; exit 1; }
for n in rug1 c1_1 c2_1 b218_1 b217_1; do $PY draw52.py $n >> $L/qp1_draw.out 2>&1 || { touch $L/QP1.FAIL; exit 1; }; done
( nice -n 19 $PY dev52.py V1 > $L/d_V1.log 2>&1 ) || { touch $L/QP1.FAIL; exit 1; }
touch $L/QP1.DONE
