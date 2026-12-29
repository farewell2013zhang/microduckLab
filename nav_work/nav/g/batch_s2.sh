#!/bin/zsh
# 17.47 MAP_HIT_CONFIRM: (0) 150 s all-stress smoke on s8; (1) no stress + confirm on tuning seeds (must not lose vs g15);
# (2) all stress + confirm on tuning seeds
cd /Users/samsung-pc/MicroduckLab/nav_work/nav
run() { df -h / | tail -1; echo "== $*"; }
run smoke; EXPLORE_S=150 TAG=c0 ./run_g12S.sh 8 2>&1 | grep -E "^==|coverage|penalised|static"
for s in 8 10 12 9 11 13; do
  run "c1 s$s no stress"; STL=0 SG=0,0 SLAG=0 STI=0,0 TAG=c1 ./run_g12S.sh $s 2>&1 | grep -E "^==|coverage|penalised|static"
done
for s in 8 10 12 9 11 13; do
  run "c2 s$s all stress"; TAG=c2 ./run_g12S.sh $s 2>&1 | grep -E "^==|coverage|penalised|static"
done
echo S2 DONE
