#!/bin/bash
# T52 iteration 2 (V2 = ex52b/seg52b, third agent: + left-view stop, own-overlap >= 50 %, rim peel (nearest colour, raw+chroma, covered/revealed), anchor cap 1.5x seed, growth cap 1.35x): probes (1 lane while dev V1 runs) + geometry measures + probe videos; then dev V2 (V1 dev stopped as disqualified, no QP1 wait)
cd /Users/samsung-pc/MicroduckLab/nav_work/nav/t52; PY=/Users/samsung-pc/MicroduckLab/.venvs/vision-sim/bin/python; L=logs; rm -f $L/QP2.DONE $L/QP2.FAIL
df -h / | tail -1 > $L/qp2.df
for a in "rug2 t42v_l_s233 2280 2380" "c1_2 t42v_l_s218 2612 2678" "c2_2 t42v_l_s218 7278 7353" "b218_2 t42v_l_s218 6250 6300" "b217_2 t42v_l_s217 7440 7500"; do
  nice -n 19 $PY probe52b.py $a >> $L/qp2_p.out 2>&1 || { touch $L/QP2.FAIL; exit 1; }
done
$PY measure52.py rug2 2357 2366 > /dev/null 2>&1 || { touch $L/QP2.FAIL; exit 1; }
$PY measure52.py rug2 2340 2370 > /dev/null 2>&1 || { touch $L/QP2.FAIL; exit 1; }
$PY measure52.py rug1 2340 2370 > /dev/null 2>&1 || { touch $L/QP2.FAIL; exit 1; }
for n in rug2 c1_2 c2_2 b218_2 b217_2; do $PY draw52.py $n >> $L/qp2_draw.out 2>&1 || { touch $L/QP2.FAIL; exit 1; }; done
df -h / | tail -1 >> $L/qp2.df
( nice -n 19 $PY dev52b.py V2 > $L/d_V2.log 2>&1 ) || { touch $L/QP2.FAIL; exit 1; }
touch $L/QP2.DONE
