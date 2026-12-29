#!/bin/zsh
# 17.47 x: robust yaw estimate + one-time retro heading fix (run_g19S.sh, target_gc18). 300 s stress on s8 and s10, then full no-stress.
cd /Users/samsung-pc/MicroduckLab/nav_work/nav
for s in 8 10; do
for cfg in "xy1 0 0,0.03 0 0,0" "xa1 1 1,0.03 30 1,0.5" "xt2 0 0,0 0 0,0.5" "xt1 0 0,0 0 1,0" "xn1 1 0,0 0 0,0"; do
  set -- ${=cfg}
  df -h / | tail -1
  echo "== $1 s$s STL=$2 SG=$3 SLAG=$4 STI=$5"
  EXPLORE_S=300 STL=$2 SG=$3 SLAG=$4 STI=$5 TAG=$1 ./run_g19S.sh $s 2>&1 | grep -E "^==|coverage|penalised|static|retro"
done
done
for s in 9 10 8 11 12 13; do
  df -h / | tail -1
  echo "== x3 s$s no stress"
  STL=0 SG=0,0 SLAG=0 STI=0,0 TAG=x3 ./run_g19S.sh $s 2>&1 | grep -E "^==|coverage|penalised|static|retro"
done
echo X DONE
