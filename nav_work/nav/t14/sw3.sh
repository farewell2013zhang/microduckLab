#!/bin/zsh
# T14 sweep 3 (after sweep 2): HLD with slide-region ban (B=1), with / without the whole-region epi cue
cd /Users/samsung-pc/MicroduckLab/nav_work/nav/t14
while ! grep -q "SW2 DONE" logs/sw2.log; do sleep 60; done
C3="TRUST=ev:4:1:3:30 ACQ=gap:2:22:4:2 SHOLD=mem:150:0:1:0.5"
FEAT=1 ./rp14.sh hAb "$C3 HLD=h:0.0:2:0:1"
FEAT=1 ./rp14.sh hAw "$C3 HLD=h:0.0:2:0.1:1"
echo SW3 DONE
