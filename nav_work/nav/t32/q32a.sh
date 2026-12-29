#!/bin/zsh
# T32 step 1 queue: chk32 on the 12 tuning recordings, nets surface,be7f,none, 2 in parallel. Ends with DONE/FAIL marker in logs/q32a.log
cd /Users/samsung-pc/MicroduckLab/nav_work/nav/t32
PY=/Users/samsung-pc/MicroduckLab/.venvs/vision-sim/bin/python
free=$(df -g /System/Volumes/Data | tail -1 | awk '{print $4}'); [ "$free" -lt 8 ] && { echo "FAIL disk $free"; exit 1; }
TAGS=$(for a in t9b t9f1 t9f2 t9f12; do for s in 37 39 42; do echo "${a}_l_s$s"; done; done)
echo $TAGS | tr ' ' '\n' | xargs -P 2 -I{} zsh -c "NS=6 $PY chk32.py {} surface,be7f,none > logs/chk_{}.log 2>&1 || echo FAILREC {}"
n=$(grep -l 'CHK32 DONE' logs/chk_*.log | wc -l); echo "recs done $n"
[ $n -eq 12 ] && echo Q32A DONE || echo Q32A FAIL
