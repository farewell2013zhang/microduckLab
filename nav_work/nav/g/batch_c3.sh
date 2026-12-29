#!/bin/zsh
# 17.47 c3: no stress + all 17.47 fixes (target_gc15), full runs, L3 tuning seeds
cd /Users/samsung-pc/MicroduckLab/nav_work/nav
for s in 11 8 10 12 9 13; do
  df -h / | tail -1
  echo "== c3 s$s no stress"
  STL=0 SG=0,0 SLAG=0 STI=0,0 TAG=c3 ./run_g16S.sh $s 2>&1 | grep -E "^==|coverage|penalised|static"
done
echo C3 DONE
