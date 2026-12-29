#!/bin/zsh
# t12b/batch_t12b.sh "SEEDS" "ARMS": design 055 T12b head-aim oracle (copy of t11/batch_t11.sh). One twin at a time.
# Arms: t12h = h2 (F1 touch=0.03 + APP A2), t12o = h2 + FOLLOW_HEAD_ORACLE=1 (head aims at the truth bearing while locked, follow.rs)
cd /Users/samsung-pc/MicroduckLab/nav_work/nav
for s in ${=1}; do
  for arm in ${=2}; do
    free=$(df -g / | tail -1 | awk '{print $4}'); [ "$free" -lt 8 ] && { echo "disk low ($free GB), stop"; exit 1; }
    C=(FOLLOW_HALF=22.5 MV=l EXPLORE_S=600 FOLLOW_REAL=1 FOLLOW_RETREAT_MEM=1 FOLLOW_RETREAT_STAND=1.3)
    C+=(FIX=epi:mean:0.1:touch=0.03 APP=llr:0.5:0.1:3:c)
    case $arm in
      t12h*) ;;
      t12o*) C+=(FOLLOW_HEAD_ORACLE=1) ;;
    esac
    tag=${arm}_l_s$s
    [ -f t12b/runs/$tag.jsonl ] && { echo "$tag exists, skip"; continue; }
    echo "$tag: env $C TAG=$arm ./t12b/run_t12b.sh $s   ($(date))" >> t12b/RUNS.txt
    env $C TAG=$arm ./t12b/run_t12b.sh $s > t12b/runs/log_$tag.txt 2>&1
    echo "done $tag $(date) free ${free}G"
    ./t12b/post_12b.sh $tag >> t12b/post.log 2>&1 &
  done
done
wait
echo BATCH DONE
