#!/bin/zsh
# v18b (try safety 4480d93) s10 L3, s11 L3; then step G recordings with head pose (GV=3) s8, s9
N=/Users/samsung-pc/MicroduckLab/nav_work/nav
PY=/Users/samsung-pc/MicroduckLab/.venvs/vision-sim/bin/python3
EV=/Users/samsung-pc/MicroduckLab/vision-sim/debug/design_054/eval_explore.py
for sl in "10 3" "11 3"; do a=(${=sl}); df -h / | tail -1
XENV="SLAM_MH=1 SLAM_SCALE=1 EXPLORE_LOOK=1 EXPLORE_TRY=1" zsh $N/run_e.sh $a[1] $a[2] v18b
cd $N/e; $PY $EV ex_s$a[1]_L$a[2]_v18b.jsonl ex_s$a[1]_L$a[2]_v18b.png > ev_s$a[1]_L$a[2]_v18b.txt 2>&1; sed -n 2,6p ev_s$a[1]_L$a[2]_v18b.txt
done
for s in 8 9; do df -h / | tail -1; GV=3 zsh $N/run_g.sh $s; done
