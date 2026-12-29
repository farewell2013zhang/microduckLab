#!/bin/zsh
# t45/q45b.sh: rest of q45 after the sim 'long' import fix: sim long -> tables + pictures. Marker logs/Q45B.DONE | Q45B.FAIL
N=/Users/samsung-pc/MicroduckLab/nav_work/nav/t45; cd $N; PY=/Users/samsung-pc/MicroduckLab/.venvs/vision-sim/bin/python
export OMP_NUM_THREADS=1; rm -f logs/Q45B.*; read CN CW CP < res/chosen.txt
MAXF=40 nice -n 19 $PY sim45.py long out/sim45_long.npz "$CP" > logs/sim45_long.log 2>logs/sim45_long.err || { echo long > logs/Q45B.FAIL; exit 1; }
RULEW=$CW $PY sum45g.py .fin 1 > res/rule_fin.txt 2>logs/sum.err || { echo sum > logs/Q45B.FAIL; exit 1; }
for nm in $(cut -d' ' -f1 variants.txt); do RULEW=$CW $PY sum45g.py .$nm > res/rule_$nm.txt 2>>logs/sum.err; done
echo "DONE $(date)" > logs/Q45B.DONE
