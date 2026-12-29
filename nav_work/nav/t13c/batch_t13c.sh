#!/bin/zsh
# t13c/batch_t13c.sh "SEEDS": T13c training recordings (as t13b/batch_t13b.sh): waits until no twin runs (T13a), one twin at a time,
# odd seeds real tracker (h2 + F1 + A2), even seeds truth-driven fake tracker. 420 s each. Post: sync + truth (bg).
cd /Users/samsung-pc/MicroduckLab/nav_work/nav
PY=/Users/samsung-pc/MicroduckLab/.venvs/vision-sim/bin/python
for s in ${=1}; do
  while pgrep -f "run_t13.sh|batch_t13.sh|/release/vnav-twin|train_t13c.py|pilot.sh|t13c_train.sh" >/dev/null; do sleep 30; done
  free=$(df -g / | tail -1 | awk '{print $4}'); [ "$free" -lt 12 ] && { echo "disk low ($free GB), stop"; exit 1; }
  C=(FOLLOW_HALF=22.5 MV=l EXPLORE_S=${EXS:-420} FOLLOW_RETREAT_MEM=1 FOLLOW_RETREAT_STAND=1.3)
  if [ $((s % 2)) = 1 ]; then C+=(FOLLOW_REAL=1 FIX=epi:mean:0.1:touch=0.03 APP=llr:0.5:0.1:3:c); else C+=(FOLLOW_REAL=0); fi
  tag=t13c_l_s$s
  [ -f t13c/runs/$tag.jsonl ] && { echo "$tag exists, skip"; continue; }
  echo "$tag: env $C TAG=t13c ./t13c/run_t13c.sh $s   ($(date))" >> t13c/RUNS.txt
  env $C TAG=t13c ./t13c/run_t13c.sh $s > t13c/runs/log_$tag.txt 2>&1
  echo "done $tag $(date +%T) free ${free}G"
  ( cd t13c && $PY sync_13c.py $tag > runs/sync_$tag.log 2>&1 && $PY truth_13c.py $tag > runs/truth_$tag.log 2>&1; echo "post $tag rc $?" ) &
done
wait
echo BATCH DONE
