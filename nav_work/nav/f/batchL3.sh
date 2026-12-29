#!/bin/zsh
# step F live at L3 on tuning maps s8L3/s9L3 (design 054 17.32, 2026-11-29)
cd /Users/samsung-pc/MicroduckLab/nav_work/nav
for t in 8:1 8:2 8:3 8:4 8:5 9:1 9:2 9:3 9:4 9:5; do
  m=${t%:*}; k=${t#*:}
  ./run_fL.sh $m $k > f/logsL3/f_${m}k${k}L3.log 2>&1
  grep -h '"result"' f/logsL3/f_${m}k${k}L3.log >> f/liveL3.jsonl
  grep -h '"result"' f/logsL3/f_${m}k${k}L3.log | cut -c1-250; grep -h "robot said\|MCL            position" f/logsL3/f_${m}k${k}L3.log
done
echo BATCH DONE
