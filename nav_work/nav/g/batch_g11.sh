#!/bin/zsh
# design 054 17.46h: g10 + ESCAPE_SWEEP + EXPLORE_TRY_MOVE 0.3, L3 tuning seeds (2026-12-01)
cd /Users/samsung-pc/MicroduckLab/nav_work/nav
for s in 8 10 12 9 11 13; do
  df -h / | tail -1
  TAG=g11 ./run_g8L.sh $s > g/g11_s${s}L3.log 2>&1
  echo "== g11 s$s"; grep -h "coverage\|penalised\|movable\|ends {" g/g11_s${s}L3.log | cut -c1-220
done
echo "G11 DONE"
