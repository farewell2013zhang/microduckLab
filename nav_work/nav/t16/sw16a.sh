#!/bin/zsh
# T16 sweep A on the 12 tuning recordings (one replay at a time): per-object evidence OBJ, post-slide guard PSG (on hAw)
cd /Users/samsung-pc/MicroduckLab/nav_work/nav/t16
C3="TRUST=ev:4:1:3:30 ACQ=gap:2:22:4:2 SHOLD=mem:150:0:1:0.5"
HW="HLD=h:0.0:2:0.1:1"
./chk16.sh off2 "$C3" t9f12_l_s42 > logs/chk_off2.txt 2>&1
./rp16.sh o7 "$C3 OBJ=o:7:2.0:150"
./rp16.sh p30 "$C3 $HW PSG=p:30"
./rp16.sh o15 "$C3 OBJ=o:15:2.0:150"
./rp16.sh o7r "$C3 OBJ=o:7:2.0:150:1"
./rp16.sh p60 "$C3 $HW PSG=p:60"
echo SW16A DONE
