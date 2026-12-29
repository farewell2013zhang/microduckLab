#!/bin/zsh
# v17 = v16 + tight-grid passage + EXPLORE_TRY=1 (try narrow passages). L1/L2 s8 s9 (vs v14), L3 s10 s11 (vs v14). One twin at a time.
N=/Users/samsung-pc/MicroduckLab/nav_work/nav
PY=/Users/samsung-pc/MicroduckLab/.venvs/vision-sim/bin/python3
EV=/Users/samsung-pc/MicroduckLab/vision-sim/debug/design_054/eval_explore.py
ev() { cd $N/e; $PY $EV ex_$1.jsonl ex_$1.png > ev_$1.txt 2>&1; sed -n 2,5p ev_$1.txt; cd - >/dev/null; }
for sl in "8 1" "8 2" "9 1" "9 2" "10 3" "11 3"; do a=(${=sl}); XENV="SLAM_MH=1 SLAM_SCALE=1 EXPLORE_LOOK=1 EXPLORE_TRY=1" zsh $N/run_e.sh $a[1] $a[2] v17; ev s$a[1]_L$a[2]_v17; done
