#!/bin/zsh
# design 054 17.46d: g9 + MAP_HIT_KEEP, L3 tuning seeds; waits for the formal baseline batch (one twin at a time)
cd /Users/samsung-pc/MicroduckLab/nav_work/nav
while ! grep -q "BASE DONE" g/batch_formal_base.log 2>/dev/null; do sleep 60; done
for s in 8 10 12 9 11 13; do
  df -h / | tail -1
  TAG=g10 ./run_g7L.sh $s > g/g10_s${s}L3.log 2>&1
  echo "== g10 s$s"; grep -h "coverage\|penalised\|movable\|ends {" g/g10_s${s}L3.log | cut -c1-220
done
echo "G10 DONE"
