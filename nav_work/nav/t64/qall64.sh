#!/bin/zsh
# t64/qall64.sh: final T64 (dev r2 config) then late variant T64b (VMIN=0.3,TRIM=1, untuned), then mktab64. Markers logs/QALL64.DONE|FAIL.
cd /Users/samsung-pc/MicroduckLab/nav_work/nav/t64; rm -f logs/QALL64.DONE logs/QALL64.FAIL
./q64f.sh "" T64 || { echo "FAIL T64 $(date)" > logs/QALL64.FAIL; exit 1; }
./q64f.sh "VMIN=0.3,TRIM=1" T64b || { echo "FAIL T64b $(date)" > logs/QALL64.FAIL; exit 1; }
/Users/samsung-pc/MicroduckLab/.venvs/vision-sim/bin/python mktab64.py > logs/mktab64.log 2>&1 || { echo "FAIL mktab $(date)" > logs/QALL64.FAIL; exit 1; }
echo "DONE $(date)" > logs/QALL64.DONE
