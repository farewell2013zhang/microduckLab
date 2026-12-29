#!/bin/zsh
# T32 step 1d: after q32c: sim sanity full res (3 nets, NS=2) on simrec 22 + first 20 t13c seqs; 2 parallel. (q32b's sim part failed: xargs -I line too long.)
cd /Users/samsung-pc/MicroduckLab/nav_work/nav/t32
PY=/Users/samsung-pc/MicroduckLab/.venvs/vision-sim/bin/python
while ! grep -q 'Q32C' logs/q32c.log; do sleep 60; done
free=$(df -g /System/Volumes/Data | tail -1 | awk '{print $4}'); [ "$free" -lt 8 ] && { echo "Q32D FAIL disk $free"; exit 1; }
$PY -c "import sys; sys.path.insert(0,'../t31'); import sim31; print('\n'.join(sim31.seqs('simrec') + sim31.seqs('t13c')[:20]))" > logs/seqs32d.txt
xargs -P 2 -L 1 ./runs32.sh < logs/seqs32d.txt
n=$(grep -l 'CHK32 DONE' logs/chks_*.log | wc -l); echo "sim done $n"
[ $n -ge 40 ] && echo Q32D DONE || echo Q32D FAIL
