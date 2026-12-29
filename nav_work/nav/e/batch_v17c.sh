#!/bin/zsh
# s10 L3 again after the try_ok-on-start fix (7bb0591)
N=/Users/samsung-pc/MicroduckLab/nav_work/nav
PY=/Users/samsung-pc/MicroduckLab/.venvs/vision-sim/bin/python3
EV=/Users/samsung-pc/MicroduckLab/vision-sim/debug/design_054/eval_explore.py
df -h / | tail -1
XENV="SLAM_MH=1 SLAM_SCALE=1 EXPLORE_LOOK=1 EXPLORE_TRY=1" zsh $N/run_e.sh 10 3 v17c
cd $N/e; $PY $EV ex_s10_L3_v17c.jsonl ex_s10_L3_v17c.png > ev_s10_L3_v17c.txt 2>&1; sed -n 2,6p ev_s10_L3_v17c.txt
