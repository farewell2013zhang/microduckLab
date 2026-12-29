#!/bin/zsh
cd /Users/samsung-pc/MicroduckLab/nav_work/nav/t16
C3="TRUST=ev:4:1:3:30 ACQ=gap:2:22:4:2 SHOLD=mem:150:0:1:0.5"
HW="HLD=h:0.0:2:0.1:1"
./rp16.sh o7v "$C3 OBJ=o:7:2.0:150:0:1"
./rp16.sh o7z "$C3 OBJ=o:7:1.5:150:0:1"
./rp16.sh cmb "$C3 OBJ=o:7:1.5:150:0:1 $HW PSG=p:30"
echo SW16B DONE
