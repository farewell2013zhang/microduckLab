#!/bin/zsh
# t65/qall65.sh: final T65 (dev r2 config, HP default) then T65c (+ item 4 on the confirmed regions, BGC=1), mktab65, final probe pictures.
# Markers logs/QALL65.DONE|FAIL.
cd /Users/samsung-pc/MicroduckLab/nav_work/nav/t65; rm -f logs/QALL65.DONE logs/QALL65.FAIL; PY=/Users/samsung-pc/MicroduckLab/.venvs/vision-sim/bin/python
./q65f.sh "" T65 || { echo "FAIL T65 $(date)" > logs/QALL65.FAIL; exit 1; }
./q65f.sh "BGC=1" T65c || { echo "FAIL T65c $(date)" > logs/QALL65.FAIL; exit 1; }
$PY mktab65.py > logs/mktab65.log 2>&1 || { echo "FAIL mktab $(date)" > logs/QALL65.FAIL; exit 1; }
T4=../t64/out/final_T64; F=out/final_T65; FC=out/final_T65c; I=../t61e/out/final; mkdir -p draw/final_probe
{ $PY cmp65.py sim vs59rea_hall_wood_window_s321 63 72 1 $T4/sim $F/sim draw/final_probe/s321_63_72_floorband_T64_vs_T65.jpg "T64 (before item 4)" "T65 (after item 4)"
  $PY probe65.py sim vs59rea_hall_wood_window_s321 63 72 $T4/sim draw/final_probe/s321_63_72_item4_labels_on_T64_held.jpg held
  $PY cmp65.py sim vs59rea_hall_wood_window_s321 35 130 5 $T4/sim $F/sim draw/final_probe/s321_35_130_T64_vs_T65.jpg T64 T65
  $PY cmp65.py sim vs59seq_carpet_rolling_s300 35 100 3 $T4/sim $F/sim draw/final_probe/s300_35_100_T64_vs_T65.jpg T64 T65
  $PY cmp65.py sim vs59seq_carpet_rolling_s300 3 30 1 $I/sim/main1/C12_S3+S4 $FC/sim draw/final_probe/s300_3_30_T61e_vs_T65c_snap.jpg T61e T65c
  $PY cmp65.py fresh59 t59c_l_s282 3528 3607 4 $T4/fresh59 $F/fresh59 draw/final_probe/s282_3528_3607_T64_vs_T65.jpg T64 T65
  $PY cmp65.py sim vs59seq_tile_fast_s301 47 64 1 $T4/sim $F/sim draw/final_probe/s301_47_64_T64_vs_T65.jpg T64 T65
  $PY bgsum65.py $F; $PY bgsum65.py $FC; } > logs/final_probe.log 2>&1
echo "DONE $(date)" > logs/QALL65.DONE
