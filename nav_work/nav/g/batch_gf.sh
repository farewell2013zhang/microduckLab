#!/bin/zsh
# 17.43 camera floor L3 explore
cd /Users/samsung-pc/MicroduckLab/nav_work/nav
for s in "$@"; do df -h / | tail -1; ./run_gfL.sh $s > g/gf_s${s}L3.log 2>&1; tail -16 g/gf_s${s}L3.log; done
echo "GF DONE"
