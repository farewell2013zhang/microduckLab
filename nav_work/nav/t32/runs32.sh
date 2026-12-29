#!/bin/zsh
# runs32.sh SEQ: one sim sanity check (full res, 3 nets, NS=2) -> logs/chks_<seq with / -> _>.log
cd /Users/samsung-pc/MicroduckLab/nav_work/nav/t32
L=logs/chks_${1//\//_}.log
NS=2 /Users/samsung-pc/MicroduckLab/.venvs/vision-sim/bin/python chk32sx.py $1 surface,be7f,none > $L 2>&1 || echo FAILSEQ $1
