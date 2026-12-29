#!/bin/zsh
# 17.40 item C direction 1: L3 explore with EXPLORE_TRY_GAP=0 (target_gc3) on tuning seeds
cd /Users/samsung-pc/MicroduckLab/nav_work/nav
for s in "$@"; do df -h / | tail -1; ./run_gtL.sh $s > g/gt_s${s}L3.log 2>&1; tail -16 g/gt_s${s}L3.log; done
echo "GT DONE"
