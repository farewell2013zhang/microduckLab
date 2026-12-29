#!/bin/zsh
N=/Users/samsung-pc/MicroduckLab/nav_work/nav; cd $N/diag45; PY=/Users/samsung-pc/MicroduckLab/.venvs/vision-sim/bin/python
export OMP_NUM_THREADS=1 HS=1 TMV=1; rm -f logs/Q45C.DONE logs/Q45C.FAIL
for s in 217 218 233; do nice -n 19 $PY look45b.py t42v_l_s$s >> logs/q45.log 2>logs/look45c.t42v_l_s$s.err || { echo "look45c $s" > logs/Q45C.FAIL; exit 1; }; done
echo "DONE $(date)" > logs/Q45C.DONE
