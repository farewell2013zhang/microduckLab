#!/bin/zsh
# t23/chain1.sh: wait for gen23 to end, then train Pt23e (INIT Et13e3).
cd /Users/samsung-pc/MicroduckLab/nav_work/nav/t23
while pgrep -f "[g]en23.sh" >/dev/null; do sleep 60; done
ls data/train | grep -c npz
./run_t23.sh Pt23e Et13e3 0
