#!/bin/zsh
cd /Users/samsung-pc/MicroduckLab/nav_work/nav/t17
until grep -q "S2 DONE" logs/s2.log; do sleep 30; done
./rp17.sh hset "TRUST=ev:4:1:3:30 ACQ=gap:2:22:4:2 SHOLD=mem:150:0:1:0.5 FEAT17=1 HSE=h:-99:99:1"
~/MicroduckLab/.venvs/vision-sim/bin/python m17.py off t17 c3f chw275 hse2 mpc40 cmb hset > logs/m17_s3.txt 2>&1
echo S3 DONE
