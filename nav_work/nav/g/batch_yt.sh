#!/bin/zsh
# 17.47 online yaw scale / tilt estimates (target_gc15, run_g16S.sh), 300 s on s8; compare e2 / e3 / e4 (target_gc10)
cd /Users/samsung-pc/MicroduckLab/nav_work/nav
for cfg in "y1 0 0,0.03 0 0,0" "t1 0 0,0 0 1,0" "n1 1 0,0 0 0,0" "a1 1 1,0.03 30 1,0.5" "t2 0 0,0 0 0,0.5"; do
  set -- ${=cfg}
  df -h / | tail -1
  echo "== $1 STL=$2 SG=$3 SLAG=$4 STI=$5 (+confirm, drop count, try exit, yaw est, tilt est)"
  EXPLORE_S=300 STL=$2 SG=$3 SLAG=$4 STI=$5 TAG=$1 ./run_g16S.sh 8 2>&1 | grep -E "^==|coverage|penalised|static"
done
echo YT DONE
