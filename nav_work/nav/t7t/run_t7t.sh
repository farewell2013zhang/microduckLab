#!/bin/zsh
# t7t/run_t7t.sh: design 055 T7t - seeds 8 then 9 (l mover) with the textured mover (MOVER_TEX), same t7a config as t7/run_t7.sh, one twin at a time.
export MOVER_TEX=/Users/samsung-pc/MicroduckLab/nav_work/nav/t7t/mover_tex.png
for s in 8 9; do df -h / | tail -1; MV=l TAG=t7t /Users/samsung-pc/MicroduckLab/nav_work/nav/t7/run_t7.sh $s > /Users/samsung-pc/MicroduckLab/nav_work/nav/t7/runs/log_t7t_l_s$s.txt 2>&1; done
echo done_t7t
