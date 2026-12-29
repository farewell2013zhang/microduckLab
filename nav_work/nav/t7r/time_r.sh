#!/bin/zsh
# t7r/time_r.sh SUF THREADS TAG F0 F1: trk_r.py (FU f1 defaults) on E-cores only (taskpolicy -c background), cv2 / torch 1 thread,
# vpy THREADS; then per-2-frame CPU time of the tracker without the net forward pass (time_sum.py).
cd /Users/samsung-pc/MicroduckLab/nav_work/nav/t7r
PY=/Users/samsung-pc/MicroduckLab/.venvs/vision-sim/bin/python
env COAST_H=1 COAST_CONF=6 COAST_YOUNG=2 COAST_OFF=4 COAST_VDECAY=0.85 VPY_THREADS=$2 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 taskpolicy -c background $PY trk_r.py $3 $1 $4 $5 > logs/time$1.log 2>&1
$PY time_sum.py out/$3.trk_aligned_FU$1.jsonl >> logs/time$1.log
