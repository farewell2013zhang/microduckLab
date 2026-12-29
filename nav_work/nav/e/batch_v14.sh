#!/bin/zsh
# v14 = v13 + Manhattan heading (SLAM_MH=1, design 054 17.9); L3 s9 then s8, one twin at a time, then evaluate
N=/private/tmp/claude-502/-Users-samsung-pc-MicroduckLab/f76b1733-92d5-450d-b524-2eb5435ad915/scratchpad/nav
PY=/Users/samsung-pc/MicroduckLab/.venvs/vision-sim/bin/python3
EV=/Users/samsung-pc/MicroduckLab/vision-sim/debug/design_054/eval_explore.py
for sl in "9 3" "8 3"; do XENV="SLAM_MH=1" zsh $N/run_e.sh ${=sl} v14; done
cd $N/e
for r in s9_L3 s8_L3; do $PY $EV ex_${r}_v14.jsonl ex_${r}_v14.png > ev_${r}_v14.txt 2>&1; done
