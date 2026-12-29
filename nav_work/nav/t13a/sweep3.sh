#!/bin/zsh
cd /Users/samsung-pc/MicroduckLab/nav_work/nav/t13a
while ! grep -q "SWEEP2 DONE" logs/sweep2.log; do sleep 10; done
./rp13.sh combo2 "TRUST=ev:4:1:3:30 ACQ=gap:2:22:4:2 SHOLD=mem:150:0:1"
echo SWEEP3 DONE
