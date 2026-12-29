#!/bin/zsh
# 17.47d A: all-stress loop-match trap ablation on s8 (300 s, run_g20S.sh / target_gc19). Base xa1 = STL1 SG1,0.03 SLAG30 STI1,0.5.
cd /Users/samsung-pc/MicroduckLab/nav_work/nav
for cfg in "aa0 1 1,0.03 30 1,0.5 1" "ar0 1 1,0.03 30 1,0.5 0" "al0 1 1,0.03 0 1,0.5 1" "ai0 1 1,0.03 30 0,0 1" "an0 0 1,0.03 30 1,0.5 1" "ag0 1 0,0 30 1,0.5 1"; do
  set -- ${=cfg}
  df -h / | tail -1
  echo "== $1 s8 STL=$2 SG=$3 SLAG=$4 STI=$5 YR=$6"
  EXPLORE_S=300 STL=$2 SG=$3 SLAG=$4 STI=$5 YR=$6 TAG=$1 ./run_g20S.sh 8 2>&1 | grep -E "^==|coverage|penalised|static|retro|accepted"
done
echo A DONE
