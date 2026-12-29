#!/bin/zsh
# design 054 17.46f: formal seeds 33-36 L3 explore, g10 (g9 + MAP_HIT_KEEP), 2026-11-30
cd /Users/samsung-pc/MicroduckLab/nav_work/nav
for s in 33 34 35 36; do
  df -h / | tail -1
  TAG=g10 ./run_g7L.sh $s > g/g10_s${s}L3.log 2>&1
  echo "== g10 s$s"; grep -hE "coverage|penalised|movable" g/g10_s${s}L3.log | cut -c1-200
done
echo "FORMAL G10 DONE"
