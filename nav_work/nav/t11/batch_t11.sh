#!/bin/zsh
# t11/batch_t11.sh "SEEDS" "ARMS" APPMODE (copy of t9/batch_t9.sh): arms t11b = base h2+F1 (FIX touch=0.03), t11a = + APP=APPMODE.
# t9/batch_t9.sh "SEEDS" "ARMS" F1FIX: design 055 T9 closed-loop runs, one twin at a time; post_9.sh of the previous run runs beside the next twin.
# Arms (all = t8r settings: FOLLOW_REAL=1 FOLLOW_RETREAT_MEM=1 FOLLOW_RETREAT_STAND=1.3, no NOGO, MV=l, 600 s):
#   t9b = base (flags off)   t9f1 = + FIX=F1FIX   t9f2 = + REAL_AIM=bbox   t9f12 = both
cd /Users/samsung-pc/MicroduckLab/nav_work/nav
AM=$3
for s in ${=1}; do
  for arm in ${=2}; do
    free=$(df -g / | tail -1 | awk '{print $4}'); [ "$free" -lt 8 ] && { echo "disk low ($free GB), stop"; exit 1; }
    C=(FOLLOW_HALF=22.5 MV=l EXPLORE_S=600 FOLLOW_REAL=1 FOLLOW_RETREAT_MEM=1 FOLLOW_RETREAT_STAND=1.3)
    C+=(FIX=epi:mean:0.1:touch=0.03)
    case $arm in
      t11b) ;;
      t11a*) C+=(APP=$AM) ;;
    esac
    tag=${arm}_l_s$s
    [ -f t11/runs/$tag.jsonl ] && { echo "$tag exists, skip"; continue; }
    echo "$tag: env $C TAG=$arm ./t11/run_t11.sh $s   ($(date))" >> t11/RUNS.txt
    env $C TAG=$arm ./t11/run_t11.sh $s > t11/runs/log_$tag.txt 2>&1
    echo "done $tag $(date) free ${free}G"
    ./t11/post_11.sh $tag >> t11/post.log 2>&1 &
  done
done
wait
echo BATCH DONE
