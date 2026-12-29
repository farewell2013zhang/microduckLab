#!/bin/zsh
cd /Users/samsung-pc/MicroduckLab/nav_work/nav/t13a
./rp13.sh off13 "" "t9b_l_s37 t9f12_l_s42"
./rp13.sh tr2 "TRUST=ev:2:1:3:30"
./rp13.sh hold "SHOLD=mem:150:0:1"
./rp13.sh acq "ACQ=gap:2:22"
./rp13.sh tr4 "TRUST=ev:4:1:3:30"
echo SWEEP1 DONE
