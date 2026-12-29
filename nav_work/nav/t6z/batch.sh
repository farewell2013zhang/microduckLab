#!/bin/zsh
# design 055 T6z batch (copy of t7s/batch.sh): RUNS="tag:mv:seed:env ..." (env = comma-separated VAR=val, or -) one twin at a time
cd /Users/samsung-pc/MicroduckLab/nav_work/nav
for r in ${=RUNS}; do
  IFS=: read tag mv s ev <<< "$r"
  df -h / | tail -1
  ENVV=(); [ "$ev" != "-" ] && ENVV=(${(s:,:)ev})
  env $ENVV TAG=$tag MV=$mv EXPLORE_S=${EXPLORE_S:-600} ./t6z/run_t6z.sh $s > t6z/runs/log_${tag}_${mv}_s$s.txt 2>&1
  echo "done $r"
done
echo BATCH DONE
