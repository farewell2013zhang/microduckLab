#!/bin/zsh
cd /Users/samsung-pc/MicroduckLab/nav_work/nav/t16
C3="TRUST=ev:4:1:3:30 ACQ=gap:2:22:4:2 SHOLD=mem:150:0:1:0.5"
./rp16.sh c3 "$C3"
./rp16.sh o5 "$C3 OBJ=o:5:2.0:150:0:1"
./rp16.sh o5z "$C3 OBJ=o:5:1.75:150:0:1"
echo SW16C DONE
