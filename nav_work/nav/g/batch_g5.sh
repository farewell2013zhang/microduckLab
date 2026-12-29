#!/bin/zsh
# design 054 17.45: camera thing points + explore fixes + try centring, L3 tuning seeds (2026-11-30)
cd /Users/samsung-pc/MicroduckLab/nav_work/nav
for s in 9 11 12 8 10 13; do
  df -h / | tail -1
  ./run_g5L.sh $s > g/g5_s${s}L3.log 2>&1
  echo "== g5 s$s"; grep -h "coverage\|penalised\|movable\|ends {" g/g5_s${s}L3.log | cut -c1-220
done
echo "G5 DONE"
