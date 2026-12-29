#!/bin/zsh
cd /Users/samsung-pc/MicroduckLab/nav_work/nav
(./t40/rp40.sh bslog "BSCORE=log BSLOG=/Users/samsung-pc/MicroduckLab/nav_work/nav/t40/out/{tag}.bslog.npz" "t9nb_l_s37 t9nb_l_s39 t9nb_l_s42 t9nf1_l_s37 t9nf1_l_s39 t9nf1_l_s42 t9nf2_l_s37 t9nf2_l_s39 t9nf2_l_s42 t9nf12_l_s37 t9nf12_l_s39 t9nf12_l_s42 " > t40/logs/q1n.log 2>&1) &
(./t40/rp40.sh bslog "BSCORE=log BSLOG=/Users/samsung-pc/MicroduckLab/nav_work/nav/t40/out/{tag}.bslog.npz" "t9b_l_s37 t9b_l_s39 t9b_l_s42 t9f1_l_s37 t9f1_l_s39 t9f1_l_s42 t9f2_l_s37 t9f2_l_s39 t9f2_l_s42 t9f12_l_s37 t9f12_l_s39 t9f12_l_s42 " > t40/logs/q1o.log 2>&1) &
wait
grep -q "RP40 bslog DONE" t40/logs/q1n.log && grep -q "RP40 bslog DONE" t40/logs/q1o.log && touch t40/logs/Q1.DONE || touch t40/logs/Q1.FAIL
