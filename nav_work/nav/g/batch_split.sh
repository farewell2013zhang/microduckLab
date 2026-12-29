#!/bin/zsh
# 17.47 split gyro (rate vs yaw scale) and tilt (bias vs jitter), 300 s on s8, binary target_gc10 (run_g11S.sh); then batch_s2
cd /Users/samsung-pc/MicroduckLab/nav_work/nav
for cfg in "e1 0 1,0 0 0,0" "e2 0 0,0.03 0 0,0" "e3 0 0,0 0 1,0" "e4 0 0,0 0 0,0.5"; do
  set -- ${=cfg}
  df -h / | tail -1
  echo "== $1 STL=$2 SG=$3 SLAG=$4 STI=$5"
  EXPLORE_S=300 STL=$2 SG=$3 SLAG=$4 STI=$5 TAG=$1 ./run_g11S.sh 8 2>&1 | grep -E "^==|coverage|penalised|static"
done
echo SPLIT DONE
./g/batch_s2.sh
