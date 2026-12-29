#!/bin/zsh
cd /Users/samsung-pc/MicroduckLab/nav_work/nav/t17
./rp17.sh chw275 "TRUST=ev:4:1:3:30 ACQ=gap:2:22:4:2 SHOLD=mem:150:0:1:0.5 FEAT17=1 CHW=c:2.75"
./rp17.sh hse2 "TRUST=ev:4:1:3:30 ACQ=gap:2:22:4:2 SHOLD=mem:150:0:1:0.5 FEAT17=1 HSE=h:-99:2"
./rp17.sh mpc40 "TRUST=ev:4:1:3:30 ACQ=gap:2:22:4:2 SHOLD=mem:150:0:1:0.5 FEAT17=1 MPC=m:40:1:150:1"
./rp17.sh cmb "TRUST=ev:4:1:3:30 ACQ=gap:2:22:4:2 SHOLD=mem:150:0:1:0.5 FEAT17=1 CHW=c:2.75 HSE=h:-99:2 MPC=m:40:1:150:1"
~/MicroduckLab/.venvs/vision-sim/bin/python m17.py off t17 c3f chw275 hse2 mpc40 cmb > logs/m17_s2.txt 2>&1
echo S2 DONE
