#!/bin/zsh
# design 055 T3 batch: FOLLOW runs (tag t3a, 600 s explore budget) then the control (FOLLOW=0, no mover, 1500 s, tag t3c)
cd /Users/samsung-pc/MicroduckLab/nav_work/nav
for s in ${=SEEDS:-8 9}; do
  df -h / | tail -1
  TAG=${TAG:-t3a} EXPLORE_S=600 ./t3/run_t3.sh $s > t3/runs/log_${TAG:-t3a}_s$s.txt 2>&1
done
echo BATCH DONE
