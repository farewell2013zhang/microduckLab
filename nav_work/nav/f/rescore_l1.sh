#!/bin/zsh
# re-run reloc (with the 17.31 free-space check, FSP=1) on the 20 recorded L1 live trials; no twin
cd /Users/samsung-pc/MicroduckLab/nav_work/nav
PY=/Users/samsung-pc/MicroduckLab/.venvs/vision-sim/bin/python3
rm -f f/live1_fsp.jsonl
for t in 8:1 8:2 8:3 8:4 8:5 8:6 8:7 8:8 8:9 8:10 9:1 9:2 9:3 9:4 9:5 9:6 9:7 9:8 9:9 9:10; do
  m=${t%:*}; k=${t#*:}; [ -f g/gx4_s${m}k$k.jsonl ] || continue
  NOLOG=1 $PY g4/reloc.py $m ${m}k$k 2>/dev/null | tail -1 >> f/live1_fsp.jsonl
done
echo RESCORE DONE
