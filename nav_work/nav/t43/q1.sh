#!/bin/zsh
# t43/q1.sh: step 1 measurement: EMO=log replays of the twin NEW 12 (rows = c3c), evidence logs t43/out/TAG.emo_log.jsonl. Marker logs/Q1.DONE | Q1.FAIL
cd /Users/samsung-pc/MicroduckLab/nav_work/nav
./t43/rp43.sh log "EMO=log" "t9nb_l_s37 t9nb_l_s39 t9nb_l_s42 t9nf1_l_s37 t9nf1_l_s39 t9nf1_l_s42 t9nf2_l_s37 t9nf2_l_s39 t9nf2_l_s42 t9nf12_l_s37 t9nf12_l_s39 t9nf12_l_s42 " > t43/logs/q1.log 2>&1 && touch t43/logs/Q1.DONE || touch t43/logs/Q1.FAIL
