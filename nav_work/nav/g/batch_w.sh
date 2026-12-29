#!/bin/zsh
# 17.47 w: yaw estimate starts from one >= 300 deg pair (run_g18S.sh, target_gc17). 300 s stress on s8 and s10, then full no-stress.
cd /Users/samsung-pc/MicroduckLab/nav_work/nav
for s in 8 10; do
for cfg in "wy1 0 0,0.03 0 0,0" "wa1 1 1,0.03 30 1,0.5" "wt2 0 0,0 0 0,0.5" "wt1 0 0,0 0 1,0" "wn1 1 0,0 0 0,0"; do
  set -- ${=cfg}
  df -h / | tail -1
  echo "== $1 s$s STL=$2 SG=$3 SLAG=$4 STI=$5"
  EXPLORE_S=300 STL=$2 SG=$3 SLAG=$4 STI=$5 TAG=$1 ./run_g18S.sh $s 2>&1 | grep -E "^==|coverage|penalised|static"
done
done
for s in 9 10 8 11 12 13; do
  df -h / | tail -1
  echo "== w3 s$s no stress"
  STL=0 SG=0,0 SLAG=0 STI=0,0 TAG=w3 ./run_g18S.sh $s 2>&1 | grep -E "^==|coverage|penalised|static"
done
echo W DONE
