#!/bin/zsh
# t13d sweep 1: c3 baseline + SHW / TRX single cues on the 12 tuning recordings (one replay at a time)
cd /Users/samsung-pc/MicroduckLab/nav_work/nav/t13d
C3="TRUST=ev:4:1:3:30 ACQ=gap:2:22:4:2 SHOLD=mem:150:0:1:0.5"
./rp13d.sh c3 "$C3"
./rp13d.sh hwA "$C3 SHW=w:0.15:0.006:0.6:0.2:4"
./rp13d.sh trx2 "$C3 TRX=x:2"
./rp13d.sh hwN "$C3 SHW=w:0:0:0.6:0:0"
./rp13d.sh hwE "$C3 SHW=w:0.15:0.006:0:0:0"
./rp13d.sh trx2w "$C3 TRX=x:2:2"
./rp13d.sh hwD "$C3 SHW=w:0:0:0:0.2:4"
echo SWEEP1 DONE
