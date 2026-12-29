#!/bin/zsh
# T20 B3: KT X (memory-exempt chains) arms
cd /Users/samsung-pc/MicroduckLab/nav_work/nav/t20
C="TRUST=ev:4:1:3:30 ACQ=gap:2:22:4:2 SHOLD=mem:150:0:1:0.5"
./rp20.sh kt1x20 "$C KT=1:5:0:20" > logs/b3a.out 2>&1 &
./rp20.sh kt1x40 "$C KT=1:5:0:40" > logs/b3b.out 2>&1 &
wait
PY=/Users/samsung-pc/MicroduckLab/.venvs/vision-sim/bin/python
$PY sum20.py c3r trg5 kt0 kt1 kt1x20 kt1x40 > res/b3.txt 2>&1
echo B3 DONE
