#!/bin/zsh
# t7s/time_s.sh SUF VPY_DIR "EXTRA ENV" TAG F0 F1: trk_s.py (h2) on E-cores only (taskpolicy -c background), 1 thread each.
cd /Users/samsung-pc/MicroduckLab/nav_work/nav/t7s
PY=/Users/samsung-pc/MicroduckLab/.venvs/vision-sim/bin/python
env COAST_H=1 COAST_CONF=6 COAST_YOUNG=2 COAST_OFF=4 COAST_VDECAY=0.85 VPY_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VPY_DIR=$2 ${=3} taskpolicy -c background $PY trk_s.py $4 $1 $5 $6 > logs/time$1.log 2>&1
