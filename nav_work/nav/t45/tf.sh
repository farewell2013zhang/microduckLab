#!/bin/zsh
# tf.sh NAME 'P_SET': full-frame tuning run (s217+s218), D summary only
cd /Users/samsung-pc/MicroduckLab/nav_work/nav/t45; PY=/Users/samsung-pc/MicroduckLab/.venvs/vision-sim/bin/python
for s in 217 218; do OUTSFX=.$1 P_SET="$2" nice -n 19 $PY grow45.py t42v_l_s$s > /dev/null & done; wait
$PY quick45.py .$1 t42v_l_s217 t42v_l_s218 | grep '^D\|synT .*G\|synS .*G\|Funk'
