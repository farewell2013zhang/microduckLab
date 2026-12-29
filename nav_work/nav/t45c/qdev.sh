#!/bin/zsh
# dev run on tuning seeds: qdev.sh NAME 'P_SET' [extra env]
N=/Users/samsung-pc/MicroduckLab/nav_work/nav/t45c; cd $N; PY=/Users/samsung-pc/MicroduckLab/.venvs/vision-sim/bin/python; export OMP_NUM_THREADS=1
P_SET="$2" OUTSFX=.$1 nice -n 19 $PY grow45c.py t42v_l_s217 > logs/$1.217.log 2> logs/$1.217.err &
P_SET="$2" OUTSFX=.$1 nice -n 19 $PY grow45c.py t42v_l_s218 > logs/$1.218.log 2> logs/$1.218.err &
wait
