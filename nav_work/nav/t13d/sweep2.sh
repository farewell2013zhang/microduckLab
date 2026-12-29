#!/bin/zsh
cd /Users/samsung-pc/MicroduckLab/nav_work/nav/t13d
C3="TRUST=ev:4:1:3:30 ACQ=gap:2:22:4:2 SHOLD=mem:150:0:1:0.5"
./rp13d.sh trxM "$C3 TRX=x:0:0:0.05:0.002:0:2"
./rp13d.sh trxE "$C3 TRX=x:2:0:0.05:0.002:1"
./rp13d.sh trxEM "$C3 TRX=x:2:0:0.05:0.002:1:2"
echo SWEEP2 DONE
