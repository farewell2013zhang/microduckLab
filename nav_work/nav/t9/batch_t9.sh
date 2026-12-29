#!/bin/zsh
# t9/batch_t9.sh "SEEDS" "ARMS" F1FIX: design 055 T9 closed-loop runs, one twin at a time; post_9.sh of the previous run runs beside the next twin.
# Arms (all = t8r settings: FOLLOW_REAL=1 FOLLOW_RETREAT_MEM=1 FOLLOW_RETREAT_STAND=1.3, no NOGO, MV=l, 600 s):
#   t9b = base (flags off)   t9f1 = + FIX=F1FIX   t9f2 = + REAL_AIM=bbox   t9f12 = both
cd /Users/samsung-pc/MicroduckLab/nav_work/nav
F1=$3
for s in ${=1}; do
  for arm in ${=2}; do
    free=$(df -g / | tail -1 | awk '{print $4}'); [ "$free" -lt 8 ] && { echo "disk low ($free GB), stop"; exit 1; }
    C=(FOLLOW_HALF=22.5 MV=l EXPLORE_S=600 FOLLOW_REAL=1 FOLLOW_RETREAT_MEM=1 FOLLOW_RETREAT_STAND=1.3)
    case $arm in
      t9b) ;;
      t9f1) C+=(FIX=$F1) ;;
      t9f2) C+=(REAL_AIM=bbox) ;;
      t9f12) C+=(FIX=$F1 REAL_AIM=bbox) ;;
    esac
    tag=${arm}_l_s$s
    [ -f t9/runs/$tag.jsonl ] && { echo "$tag exists, skip"; continue; }
    echo "$tag: env $C TAG=$arm ./t9/run_t9.sh $s   ($(date))" >> t9/RUNS.txt
    env $C TAG=$arm ./t9/run_t9.sh $s > t9/runs/log_$tag.txt 2>&1
    echo "done $tag $(date) free ${free}G"
    ./t9/post_9.sh $tag >> t9/post.log 2>&1 &
  done
done
wait
echo BATCH DONE
