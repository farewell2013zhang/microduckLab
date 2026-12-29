#!/bin/zsh
# design 054 17.46k: g13 rules after review (turn-sweep side check, look count reset), L3 tuning seeds (2026-12-01)
cd /Users/samsung-pc/MicroduckLab/nav_work/nav
for s in 8 10 12 9 11 13; do
  df -h / | tail -1
  TAG=g14 ./run_g9L.sh $s > g/g14_s${s}L3.log 2>&1
  echo "== g14 s$s"; grep -h "coverage\|penalised\|movable\|ends {" g/g14_s${s}L3.log | cut -c1-220
done
echo "G14 DONE"
