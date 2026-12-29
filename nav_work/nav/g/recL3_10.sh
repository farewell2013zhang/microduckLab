#!/bin/zsh
# step G tuning data (2026-11-29): GV4 L3 explore recordings of tuning seeds 10-12 (camera + ToF), one twin at a time
cd /Users/samsung-pc/MicroduckLab/nav_work/nav
for s in 10 11 12; do ./run_g4L.sh $s > g/rec_s${s}L3.log 2>&1; tail -1 g/rec_s${s}L3.log; df -h / | tail -1; done; echo RECL3 DONE
