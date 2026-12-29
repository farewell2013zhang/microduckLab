#!/bin/zsh
# t42b/qpost44.sh: after Q42B.DONE -> seg44 mask truth for t42g (q44.sh) -> fin44b paired CIs. Marker logs/QP44.DONE|FAIL
N=/Users/samsung-pc/MicroduckLab/nav_work/nav; PY=/Users/samsung-pc/MicroduckLab/.venvs/vision-sim/bin/python
rm -f $N/t42b/logs/QP44.DONE $N/t42b/logs/QP44.FAIL
until [ -f $N/t42b/logs/Q42B.DONE -o -f $N/t42b/logs/Q42B.FAIL ]; do sleep 60; done
[ -f $N/t42b/logs/Q42B.DONE ] || { echo q42b > $N/t42b/logs/QP44.FAIL; exit 1; }
cd $N/seg44 && nice -n 19 ./q44.sh > $N/t42b/logs/q44.out 2>&1
[ -f $N/seg44/logs/Q44.DONE ] || { echo q44 > $N/t42b/logs/QP44.FAIL; exit 1; }
cd $N; $PY t42b/fin44b.py t42g t34s > t42b/res/fin44_t42g_vs_t34s.txt 2>&1; $PY t42b/fin44b.py t42g t42f > t42b/res/fin44_t42g_vs_t42f.txt 2>&1
echo "DONE $(date)" > t42b/logs/QP44.DONE
