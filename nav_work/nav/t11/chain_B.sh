#!/bin/zsh
cd /Users/samsung-pc/MicroduckLab/nav_work/nav/t11
until grep -q "LANE 0 DONE" logs/rp_A0.log && grep -q "LANE 1 DONE" logs/rp_A1.log; do sleep 20; done
./rp11.sh 0 2 "a0.5_0.1_3_c a1.0_0.1_3_c" > logs/rp_B0.log 2>&1 &
./rp11.sh 1 2 "a0.5_0.1_3_c a1.0_0.1_3_c" > logs/rp_B1.log 2>&1 &
wait
