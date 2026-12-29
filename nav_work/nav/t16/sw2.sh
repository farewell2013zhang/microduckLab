#!/bin/zsh
# T14 sweep 2: slide guard HLD and trust window LW variants on top of c3 (12 tuning recordings, one replay at a time)
cd /Users/samsung-pc/MicroduckLab/nav_work/nav/t16
C3="TRUST=ev:4:1:3:30 ACQ=gap:2:22:4:2 SHOLD=mem:150:0:1:0.5"
FEAT=1 ./rp14.sh hA "$C3 HLD=h:0.0:2"
FEAT=1 ./rp14.sh hB "$C3 HLD=h:-0.5:2"
FEAT=1 ./rp14.sh hC "$C3 HLD=h:0.5:3"
FEAT=1 ./rp14.sh lw7 "$C3 LW=lw:7:2.0:0:0:3"
FEAT=1 ./rp14.sh lw15 "$C3 LW=lw:15:2.0:0:0:3"
FEAT=1 ./rp14.sh lw7o "$C3 LW=lw:7:2.0:1:0:3"
FEAT=1 ./rp14.sh lw15o "$C3 LW=lw:15:2.0:1:0:3"
FEAT=1 ./rp14.sh lw3o "$C3 LW=lw:3:2.0:1:0:3"
echo SW2 DONE
