#!/bin/zsh
cd /Users/samsung-pc/MicroduckLab/nav_work/nav/t17
./chk17.sh off "TRUST=ev:4:1:3:30 ACQ=gap:2:22:4:2 SHOLD=mem:150:0:1:0.5" t9f12_l_s42 > logs/chk_off.txt 2>&1
./chk17.sh c3f "TRUST=ev:4:1:3:30 ACQ=gap:2:22:4:2 SHOLD=mem:150:0:1:0.5 FEAT17=1" t9b_l_s37 > logs/chk_f17.txt 2>&1
./rp17.sh c3f "TRUST=ev:4:1:3:30 ACQ=gap:2:22:4:2 SHOLD=mem:150:0:1:0.5 FEAT17=1"
echo S1 DONE
