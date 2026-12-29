#!/bin/zsh
# design 054 17.46b: + REACH_FAR 0.4 at arrival, thing local after review + NAV_THING_LOCAL; try thing + keep raw + centring fix on top of 17.45 camera thing points + explore fixes + try centring, L3 tuning seeds (2026-11-30)
cd /Users/samsung-pc/MicroduckLab/nav_work/nav
for s in 8 10 12 9 11 13; do
  df -h / | tail -1
  TAG=g9 ./run_g6L.sh $s > g/g9_s${s}L3.log 2>&1
  echo "== g9 s$s"; grep -h "coverage\|penalised\|movable\|ends {" g/g9_s${s}L3.log | cut -c1-220
done
echo "G9 DONE"
