#!/bin/zsh
cd /Users/samsung-pc/MicroduckLab/nav_work/nav/t13e; PY=/Users/samsung-pc/MicroduckLab/.venvs/vision-sim/bin/python
for e in KS=0.93 KS=1.07 RA=0.9 RA=1.1 HALF=0.5 HALF=-0.5; do env $e $PY diag_rot.py Be7f 2>&1 | grep "=="; done; echo D2 DONE
