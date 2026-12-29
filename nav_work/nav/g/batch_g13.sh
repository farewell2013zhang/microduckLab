#!/bin/zsh
# design 054 17.46j: g12 + EXPLORE_LOOK_OK + EXPLORE_TRY_SIDE, L3 tuning seeds (2026-12-01)
cd /Users/samsung-pc/MicroduckLab/nav_work/nav
for s in 8 10 12 9 11 13; do
  df -h / | tail -1
  TAG=g13 ./run_g9L.sh $s > g/g13_s${s}L3.log 2>&1
  echo "== g13 s$s"; grep -h "coverage\|penalised\|movable\|ends {" g/g13_s${s}L3.log | cut -c1-220
done
echo "G13 DONE"
