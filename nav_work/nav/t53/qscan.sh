#!/bin/zsh
# t53/qscan.sh: full scans s217+s218 in parallel, then s233. Marker logs/QSCAN.DONE|FAIL
cd /Users/samsung-pc/MicroduckLab/nav_work/nav/t53; PY=/Users/samsung-pc/MicroduckLab/repos/microduck_rl/.venv/bin/python
export OMP_NUM_THREADS=1 MUJOCO_NUM_THREADS=1; rm -f logs/QSCAN.*
nice -n 10 $PY scan53.py t42v_l_s217 > logs/scan_s217.log 2>&1 & p1=$!
nice -n 10 $PY scan53.py t42v_l_s218 > logs/scan_s218.log 2>&1 & p2=$!
wait $p1 || { echo s217 > logs/QSCAN.FAIL; exit 1; }
nice -n 10 $PY scan53.py t42v_l_s233 > logs/scan_s233.log 2>&1 || { echo s233 > logs/QSCAN.FAIL; exit 1; }
wait $p2 || { echo s218 > logs/QSCAN.FAIL; exit 1; }
echo "DONE $(date)" > logs/QSCAN.DONE
