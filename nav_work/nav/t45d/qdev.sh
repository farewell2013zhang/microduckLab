#!/bin/zsh
# t45d/qdev.sh SFX 'P_SET': dev run on tuning seeds s217 + s218 (2 processes) + summaries
N=/Users/samsung-pc/MicroduckLab/nav_work/nav/t45d; cd $N; PY=/Users/samsung-pc/MicroduckLab/.venvs/vision-sim/bin/python; export OMP_NUM_THREADS=1
P_SET="$2" OUTSFX=.$1 nice -n 19 $PY grow45d.py t42v_l_s217 > logs/$1.217.log 2>&1 &
P_SET="$2" OUTSFX=.$1 nice -n 19 $PY grow45d.py t42v_l_s218 > logs/$1.218.log 2>&1 &
wait
echo "$1 E $(SUB=E $PY sum45d.py .$1 | head -1)"; echo "$1 R $(SUB=R $PY sum45d.py .$1 | head -1)"
