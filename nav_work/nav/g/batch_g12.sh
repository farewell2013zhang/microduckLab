#!/bin/zsh
# design 054 17.46i: g10 + ESCAPE_SWEEP + EXPLORE_TRY_MOVE 0.3 after review, L3 tuning seeds (2026-12-01)
cd /Users/samsung-pc/MicroduckLab/nav_work/nav
for s in 8 10 12 9 11 13; do
  df -h / | tail -1
  TAG=g12 ./run_g8L.sh $s > g/g12_s${s}L3.log 2>&1
  echo "== g12 s$s"; grep -h "coverage\|penalised\|movable\|ends {" g/g12_s${s}L3.log | cut -c1-220
done
echo "G12 DONE"
