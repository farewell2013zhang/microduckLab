#!/bin/zsh
# all 40 runs (runs40.txt: kind world seed), 2 at a time
export DUAL_OUT=$1
cd ~/MicroduckLab/vision-sim
cat debug/design_042/jobs/runs40.txt | xargs -P 2 -L 1 zsh -c 'debug/rust_port/dual.sh $0 $1 $2 > /dev/null; echo done $1 $2'
