#!/bin/zsh
# design 054 17.46l: g14 + TURN_FREE (TurnAway direction by free body rotation, after review), L3 tuning seeds (2026-12-01)
cd /Users/samsung-pc/MicroduckLab/nav_work/nav
for s in 8 10 12 9 11 13; do
  df -h / | tail -1
  TAG=g15 ./run_g10L.sh $s > g/g15_s${s}L3.log 2>&1
  echo "== g15 s$s"; grep -h "coverage\|penalised\|movable\|ends {" g/g15_s${s}L3.log | cut -c1-220
done
echo "G15 DONE"
