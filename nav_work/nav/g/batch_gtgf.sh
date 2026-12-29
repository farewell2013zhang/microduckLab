#!/bin/zsh
# 17.43: seeds 10-13 L3 explore, gt (EXPLORE_TRY_GAP=0) and gf (+ camera floor) alternating
cd /Users/samsung-pc/MicroduckLab/nav_work/nav
for s in 10 11 12 13; do
  for c in gt gf; do df -h / | tail -1; ./run_${c}L.sh $s > g/${c}_s${s}L3.log 2>&1; echo "== ${c} s$s"; grep -E "coverage|penalised" g/${c}_s${s}L3.log | cut -c1-120; done
done
echo "GTGF DONE"
