#!/bin/zsh
# L3 s10 s11 s13 s14: v13 (MH off) and v14 (SLAM_MH=1); then L1/L2 s8 s9 v14. One twin at a time; evaluate each run.
N=/private/tmp/claude-502/-Users-samsung-pc-MicroduckLab/f76b1733-92d5-450d-b524-2eb5435ad915/scratchpad/nav
PY=/Users/samsung-pc/MicroduckLab/.venvs/vision-sim/bin/python3
EV=/Users/samsung-pc/MicroduckLab/vision-sim/debug/design_054/eval_explore.py
ev() { cd $N/e; $PY $EV ex_$1.jsonl ex_$1.png > ev_$1.txt 2>&1; sed -n 2,5p ev_$1.txt; cd - >/dev/null; }
for s in 10 11 13 14; do
  XENV="" zsh $N/run_e.sh $s 3 v13; ev s${s}_L3_v13
  XENV="SLAM_MH=1" zsh $N/run_e.sh $s 3 v14; ev s${s}_L3_v14
done
for sl in "8 1" "8 2" "9 1" "9 2"; do a=(${=sl}); XENV="SLAM_MH=1" zsh $N/run_e.sh $a[1] $a[2] v14; ev s$a[1]_L$a[2]_v14; done
