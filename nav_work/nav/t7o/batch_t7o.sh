#!/bin/zsh
# t7o/batch_t7o.sh: the four T7o runs, one twin at a time (plain mover s8, s9; textured mover MOVER_TEX s8, s9)
cd /Users/samsung-pc/MicroduckLab/nav_work/nav
C=(FOLLOW_REAL=1 FOLLOW_HALF=22.5 FOLLOW_RETREAT_MEM=1 FOLLOW_RETREAT_STAND=1.3 MV=l EXPLORE_S=600)
for spec in t7o:8:- t7o:9:- t7ot:8:tex t7ot:9:tex; do
  IFS=: read tag s tx <<< "$spec"
  df -h / | tail -1
  X=(); [ "$tx" = "tex" ] && X=(MOVER_TEX=/Users/samsung-pc/MicroduckLab/nav_work/nav/t7t/mover_tex.png)
  echo "${tag}_l_s$s: env $C $X TAG=$tag ./t7o/run_t7o.sh $s   ($(date))" >> t7o/RUNS.txt
  env $C $X TAG=$tag ./t7o/run_t7o.sh $s > t7o/runs/log_${tag}_l_s$s.txt 2>&1
  echo "done $spec $(date)"
done
echo BATCH DONE
