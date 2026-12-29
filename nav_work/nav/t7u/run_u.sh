#!/bin/zsh
# t7u/run_u.sh VAR TAG...: run_u.py then score_u.py --draw per tag, sequentially (1 thread).
cd /Users/samsung-pc/MicroduckLab/nav_work/nav/t7u
PY=/Users/samsung-pc/MicroduckLab/.venvs/vision-sim/bin/python
V=$1; shift
for t in "$@"; do OMP_NUM_THREADS=1 $PY run_u.py $t $V > logs/run_${V}_$t.log 2>&1 && OMP_NUM_THREADS=1 $PY score_u.py $t aligned_$V --draw > logs/sc_${V}_$t.log 2>&1; done
echo DONE $V
