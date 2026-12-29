#!/bin/zsh
# 17.47 noisy local ToF only + MAP_HIT_CONFIRM 0.5 (compare d1 = same without confirm), 150 s, seeds 8 10
cd /Users/samsung-pc/MicroduckLab/nav_work/nav
for s in 8 10; do
  df -h / | tail -1
  echo "== h1 s$s STL=1 confirm"
  EXPLORE_S=150 STL=1 SG=0,0 SLAG=0 STI=0,0 TAG=h1 ./run_g12S.sh $s 2>&1 | grep -E "^==|coverage|penalised|static"
done
s=10; echo "== d1 s$s STL=1 no confirm"
EXPLORE_S=150 STL=1 SG=0,0 SLAG=0 STI=0,0 HC=0 TAG=d1 ./run_g12S.sh $s 2>&1 | grep -E "^==|coverage|penalised|static"
echo H DONE
