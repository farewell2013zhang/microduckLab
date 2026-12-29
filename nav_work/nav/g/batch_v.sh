#!/bin/zsh
# 17.47 v: yaw estimator fix + hit_evid off (run_g17S.sh, target_gc16). 300 s stress on s8, then full no-stress seeds.
cd /Users/samsung-pc/MicroduckLab/nav_work/nav
for cfg in "vy1 0 0,0.03 0 0,0" "vt2 0 0,0 0 0,0.5" "vt1 0 0,0 0 1,0" "vn1 1 0,0 0 0,0" "va1 1 1,0.03 30 1,0.5"; do
  set -- ${=cfg}
  df -h / | tail -1
  echo "== $1 STL=$2 SG=$3 SLAG=$4 STI=$5"
  EXPLORE_S=300 STL=$2 SG=$3 SLAG=$4 STI=$5 TAG=$1 ./run_g17S.sh 8 2>&1 | grep -E "^==|coverage|penalised|static"
done
for s in 9 10 8 11 12 13; do
  df -h / | tail -1
  echo "== v3 s$s no stress"
  STL=0 SG=0,0 SLAG=0 STI=0,0 TAG=v3 ./run_g17S.sh $s 2>&1 | grep -E "^==|coverage|penalised|static"
done
echo V DONE
