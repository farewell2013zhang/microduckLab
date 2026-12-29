#!/bin/zsh
# t7p/batch_t7p.sh: the T7p iteration p2 (SACC_DPS=120, NM 3 of 5), one twin at a time (s9 tuning first, then s8, textured s8, s9)
cd /Users/samsung-pc/MicroduckLab/nav_work/nav
C=(FOLLOW_REAL=1 FOLLOW_HALF=22.5 FOLLOW_RETREAT_MEM=1 FOLLOW_RETREAT_STAND=1.3 MV=l EXPLORE_S=600 STILLW=1 SACC=1 NM=1 NM_N=3 NM_M=5 SACC_DPS=120)
for spec in t7q:9:- t7q:8:- t7qt:8:tex t7qt:9:tex; do
  IFS=: read tag s tx <<< "$spec"
  df -h / | tail -1
  X=(); [ "$tx" = "tex" ] && X=(MOVER_TEX=/Users/samsung-pc/MicroduckLab/nav_work/nav/t7t/mover_tex.png)
  echo "${tag}_l_s$s: env $C $X TAG=$tag ./t7p/run_t7p.sh $s   ($(date))" >> t7p/RUNS.txt
  env $C $X TAG=$tag ./t7p/run_t7p.sh $s > t7p/runs/log_${tag}_l_s$s.txt 2>&1
  echo "done $spec $(date)"
  ./t7p/post_p.sh ${tag}_l_s$s
done
echo BATCH DONE
