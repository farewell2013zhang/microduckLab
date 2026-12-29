#!/bin/zsh
cd /Users/samsung-pc/MicroduckLab/nav_work/nav
for t in 8:2 8:3 8:4 8:5 8:6 8:7 8:8 8:9 8:10 9:1 9:2 9:3 9:4 9:5 9:6 9:7 9:8 9:9 9:10; do
  m=${t%:*}; k=${t#*:}
  ./run_f.sh $m $k > f/logs/f_${m}k$k.log 2>&1
  grep -h '"result"' f/logs/f_${m}k$k.log | cut -c1-200; grep -h "robot said\|MCL            position" f/logs/f_${m}k$k.log
done
echo BATCH DONE
