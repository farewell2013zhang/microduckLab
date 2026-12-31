#!/bin/zsh
cd /Users/samsung-pc/MicroduckLab/nav_work/nav/t75
./qfin75.sh "OVL=0.05,TMIN=3,ETAV=0.15" && ./qpost75.sh && echo DONE > logs/QALL.DONE || echo FAIL > logs/QALL.FAIL
