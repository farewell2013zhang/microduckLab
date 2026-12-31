#!/bin/zsh
cd /Users/samsung-pc/MicroduckLab/nav_work/nav/t75
./qdev75.sh r2a "OVL=0.05" && ./qdev75.sh r2b "OVL=0.05,TMIN=3,ETAV=0.15" && echo DONE > logs/QD2.DONE || echo FAIL > logs/QD2.FAIL
