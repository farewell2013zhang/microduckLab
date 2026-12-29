#!/bin/zsh
# design 054 17.46c: formal seeds 33-36 L3 explore, baselines gt and gf (2026-11-30)
cd /Users/samsung-pc/MicroduckLab/nav_work/nav
for s in 33 34 35 36; do
  for c in gt gf; do df -h / | tail -1; ./run_${c}L.sh $s > g/${c}_s${s}L3.log 2>&1; echo "== ${c} s$s"; grep -hE "coverage|penalised|movable" g/${c}_s${s}L3.log | cut -c1-200; done
done
echo "BASE DONE"
