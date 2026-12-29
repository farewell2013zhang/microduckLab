#!/bin/zsh
cd /Users/samsung-pc/MicroduckLab/nav_work/nav/t20
(./rp20.sh k1 "TRUST=ev:4:1:3:30 ACQ=gap:2:22:4:2 SHOLD=mem:150:0:1:0.5 TKD=1:n"; ./rp20.sh k1c "TRUST=ev:4:1:3:30 ACQ=gap:2:22:4:2 SHOLD=mem:150:0:1:0.5 TKD=1:c"; ./rp20.sh k1m "TRUST=ev:4:1:3:30 ACQ=gap:2:22:4:2 SHOLD=mem:150:0:1:0.5 TKD=1:n TKM=0.5:40") > logs/b1a.out 2>&1 &
(./rp20.sh k2 "TRUST=ev:4:1:3:30 ACQ=gap:2:22:4:2 SHOLD=mem:150:0:1:0.5 TKD=2:n"; ./rp20.sh k1g "TRUST=ev:4:1:3:30 ACQ=gap:2:22:4:2 SHOLD=mem:150:0:1:0.5 TKD=1:g"; ./rp20.sh k1cm "TRUST=ev:4:1:3:30 ACQ=gap:2:22:4:2 SHOLD=mem:150:0:1:0.5 TKD=1:c TKM=0.5:40") > logs/b1b.out 2>&1 &
wait
PY=/Users/samsung-pc/MicroduckLab/.venvs/vision-sim/bin/python
$PY sum20.py c3r trg5 k1 k1c k1m k2 k1g k1cm > res/b1.txt 2>&1
echo B1 DONE
