#!/bin/zsh
# t53c/qall.sh: probe round r2 (frozen candidate = dev iteration 1) -> frozen full eval (qf.sh). Marker logs/QALL.DONE | QALL.FAIL
cd /Users/samsung-pc/MicroduckLab/nav_work/nav/t53c; rm -f logs/QALL.DONE logs/QALL.FAIL
./qp.sh r2 || { echo "FAIL qp $(date)" > logs/QALL.FAIL; exit 1; }
./qf.sh; [ -f logs/QF.DONE ] || { echo "FAIL qf $(date)" > logs/QALL.FAIL; exit 1; }
echo "DONE $(date)" > logs/QALL.DONE
