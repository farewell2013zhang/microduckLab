#!/bin/zsh
# t13b/batch_t13b.sh "SEEDS": T13b training recordings, one twin at a time; odd seeds follow with the real tracker (h2 + F1 + A2,
# as t11a), even seeds with the truth-driven fake tracker (head mostly on the mover). 420 s each. Post: sync + truth (bg).
cd /Users/samsung-pc/MicroduckLab/nav_work/nav
PY=/Users/samsung-pc/MicroduckLab/.venvs/vision-sim/bin/python
for s in ${=1}; do
  free=$(df -g / | tail -1 | awk '{print $4}'); [ "$free" -lt 9 ] && { echo "disk low ($free GB), stop"; exit 1; }
  C=(FOLLOW_HALF=22.5 MV=l EXPLORE_S=${EXS:-420} FOLLOW_RETREAT_MEM=1 FOLLOW_RETREAT_STAND=1.3)
  if [ $((s % 2)) = 1 ]; then C+=(FOLLOW_REAL=1 FIX=epi:mean:0.1:touch=0.03 APP=llr:0.5:0.1:3:c); else C+=(FOLLOW_REAL=0); fi
  tag=t13b_l_s$s
  [ -f t13b/runs/$tag.jsonl ] && { echo "$tag exists, skip"; continue; }
  echo "$tag: env $C TAG=t13b ./t13b/run_t13b.sh $s   ($(date))" >> t13b/RUNS.txt
  env $C TAG=t13b ./t13b/run_t13b.sh $s > t13b/runs/log_$tag.txt 2>&1
  echo "done $tag $(date) free ${free}G"
  ( cd t13b && $PY sync_13b.py $tag > runs/sync_$tag.log 2>&1 && $PY truth_13b.py $tag > runs/truth_$tag.log 2>&1; echo "post $tag rc $?" ) &
done
wait
echo BATCH DONE
