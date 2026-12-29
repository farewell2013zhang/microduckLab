#!/bin/zsh
# 17.47e: loop-return backoff (run_g21S.sh / target_gc20). All stress 300 s on s8, s10; then full no-stress s8, s9.
cd /Users/samsung-pc/MicroduckLab/nav_work/nav
for s in 8 10; do
  df -h / | tail -1; echo "== ab1 s$s all stress LRX=12"
  EXPLORE_S=300 STL=1 SG=1,0.03 SLAG=30 STI=1,0.5 TAG=ab1 ./run_g21S.sh $s 2>&1 | grep -E "^==|coverage|penalised|static|retro|loop return"
done
for s in 8 9; do
  df -h / | tail -1; echo "== ab3 s$s no stress LRX=12"
  STL=0 SG=0,0 SLAG=0 STI=0,0 TAG=ab3 ./run_g21S.sh $s 2>&1 | grep -E "^==|coverage|penalised|static|retro|loop return"
done
echo B2 DONE
