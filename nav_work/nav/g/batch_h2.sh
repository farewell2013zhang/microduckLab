#!/bin/zsh
# 17.47 noisy local ToF only + MAP_HIT_CONFIRM 0.5 + drop count confirm (target_gc12), 150 s, seeds 8 10
cd /Users/samsung-pc/MicroduckLab/nav_work/nav
for s in 8 10; do
  df -h / | tail -1
  echo "== h2 s$s STL=1 confirm+dropn"
  EXPLORE_S=150 STL=1 SG=0,0 SLAG=0 STI=0,0 TAG=h2 ./run_g13S.sh $s 2>&1 | grep -E "^==|coverage|penalised|static"
done
echo H2 DONE
