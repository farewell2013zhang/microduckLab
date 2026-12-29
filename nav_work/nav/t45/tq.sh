#!/bin/zsh
# tq.sh NAME 'P_SET': tuning run (candidate only) on s217+s218 -> out/*.grow45.NAME.jsonl, then quick table
cd /Users/samsung-pc/MicroduckLab/nav_work/nav/t45; PY=/Users/samsung-pc/MicroduckLab/.venvs/vision-sim/bin/python
for s in 217 218; do NOFULL=1 OUTSFX=.$1 P_SET="$2" nice -n 19 $PY grow45.py t42v_l_s$s > /dev/null & done; wait
$PY quick45.py .$1 t42v_l_s217 t42v_l_s218 | grep -v '>3\|1.5-3\|0.6-1.5\|fixO'
