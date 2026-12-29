#!/bin/zsh
# diag45/q45b.sh: look45b (long-baseline variant) for the 3 t42v runs. Marker logs/Q45B.DONE | logs/Q45B.FAIL
N=/Users/samsung-pc/MicroduckLab/nav_work/nav; cd $N/diag45; PY=/Users/samsung-pc/MicroduckLab/.venvs/vision-sim/bin/python
export OMP_NUM_THREADS=1 HS=1; rm -f logs/Q45B.DONE logs/Q45B.FAIL
for s in 217 218 233; do nice -n 19 $PY look45b.py t42v_l_s$s >> logs/q45.log 2>logs/look45b.t42v_l_s$s.err || { echo "look45b $s" > logs/Q45B.FAIL; exit 1; }; done
echo "DONE $(date)" > logs/Q45B.DONE
