#!/bin/zsh
# t7p/batch_t7p.sh: the four T7p online runs with all three fixes, one twin at a time (s9 tuning first, then s8, textured s8, s9)
cd /Users/samsung-pc/MicroduckLab/nav_work/nav
C=(FOLLOW_REAL=1 FOLLOW_HALF=22.5 FOLLOW_RETREAT_MEM=1 FOLLOW_RETREAT_STAND=1.3 MV=l EXPLORE_S=600 STILLW=1 SACC=1 NM=1 NM_N=4 NM_M=6)
for spec in t7p:9:- t7p:8:- t7pt:8:tex t7pt:9:tex; do
  IFS=: read tag s tx <<< "$spec"
  df -h / | tail -1
  X=(); [ "$tx" = "tex" ] && X=(MOVER_TEX=/Users/samsung-pc/MicroduckLab/nav_work/nav/t7t/mover_tex.png)
  echo "${tag}_l_s$s: env $C $X TAG=$tag ./t7p/run_t7p.sh $s   ($(date))" >> t7p/RUNS.txt
  env $C $X TAG=$tag ./t7p/run_t7p.sh $s > t7p/runs/log_${tag}_l_s$s.txt 2>&1
  echo "done $spec $(date)"
  ./t7p/post_p.sh ${tag}_l_s$s
done
echo BATCH DONE
