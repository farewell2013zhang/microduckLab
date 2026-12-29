#!/bin/zsh
cd /Users/samsung-pc/MicroduckLab/nav_work/nav/t13a
while ! grep -q "SWEEP1 DONE" logs/sweep1.log; do sleep 10; done
./rp13.sh acqE "ACQ=gap:2:22:4:2"
./rp13.sh holdS "SHOLD=mem:150:0:3"
./rp13.sh combo "TRUST=ev:4:1:3:30 ACQ=gap:2:22:4:2 SHOLD=mem:150:0:3"
echo SWEEP2 DONE
