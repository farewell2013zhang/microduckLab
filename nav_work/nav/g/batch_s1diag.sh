#!/bin/zsh
# 17.47 single-factor short runs (150 s) on seed 8: which stress traps the robot
cd /Users/samsung-pc/MicroduckLab/nav_work/nav
for cfg in "d1 1 0,0 0 0,0" "d2 0 0,0 0 1,0.5" "d3 0 1,0.03 0 0,0" "d4 0 0,0 30 0,0"; do
  set -- ${=cfg}
  df -h / | tail -1
  echo "== $1 STL=$2 SG=$3 SLAG=$4 STI=$5"
  EXPLORE_S=150 STL=$2 SG=$3 SLAG=$4 STI=$5 TAG=$1 ./run_g11S.sh 8 2>&1 | grep -E "^==|coverage|penalised|static"
done
echo DIAG DONE
