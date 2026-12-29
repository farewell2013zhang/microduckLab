#!/bin/zsh
cd /Users/samsung-pc/MicroduckLab/nav_work/nav/t18
B="TRUST=ev:4:1:3:30 ACQ=gap:2:22:4:2 SHOLD=mem:150:0:1:0.5"
./rp17.sh d10 "$B DEC=d:10:2"
./rp17.sh d5 "$B DEC=d:5:2"
./rp17.sh d20 "$B DEC=d:20:2"
./rp17.sh m2 "$B DEC=d:1000000:2"
./rp17.sh d10k "$B DEC=d:10:2 CONF=k:2:1"
./rp17.sh c3k "$B CONF=k:2:1"
~/MicroduckLab/.venvs/vision-sim/bin/python m17.py off t18 t17/c3f d10 d5 d20 m2 d10k c3k > logs/m18_s1.txt 2>&1
echo S1 DONE
