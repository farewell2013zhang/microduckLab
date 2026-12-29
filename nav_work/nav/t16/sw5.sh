#!/bin/zsh
cd /Users/samsung-pc/MicroduckLab/nav_work/nav/t16
while ! grep -q "SW4 DONE" logs/sw4.log; do sleep 60; done
C3="TRUST=ev:4:1:3:30 ACQ=gap:2:22:4:2 SHOLD=mem:150:0:1:0.5"
FEAT=1 ./rp14.sh hBw "$C3 HLD=h:-0.5:2:0.1:1"
echo SW5 DONE
