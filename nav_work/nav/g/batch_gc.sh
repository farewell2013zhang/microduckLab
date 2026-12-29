#!/bin/zsh
# step G live camera heading, L3 tuning seeds 8-12 (design 054 17.35, 2026-11-29)
cd /Users/samsung-pc/MicroduckLab/nav_work/nav
for s in 8 9 10 11 12; do
  ./run_gcL.sh $s > g/gc_s${s}L3.log 2>&1; tail -3 g/gc_s${s}L3.log
done
echo "GC DONE"
