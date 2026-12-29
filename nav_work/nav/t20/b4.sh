#!/bin/zsh
cd /Users/samsung-pc/MicroduckLab/nav_work/nav/t20
C="TRUST=ev:4:1:3:30 ACQ=gap:2:22:4:2 SHOLD=mem:150:0:1:0.5"
./rp20.sh kt1g2 "$C KT=1:5:0:0:2" > logs/b4a.out 2>&1 &
./rp20.sh kt1g3 "$C KT=1:5:0:0:3" > logs/b4b.out 2>&1 &
wait
PY=/Users/samsung-pc/MicroduckLab/.venvs/vision-sim/bin/python
$PY sum20.py c3r trg5 kt0 kt1 kt1g2 kt1g3 > res/b4.txt 2>&1
echo B4 DONE
