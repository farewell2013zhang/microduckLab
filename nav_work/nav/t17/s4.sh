#!/bin/zsh
cd /Users/samsung-pc/MicroduckLab/nav_work/nav/t17
until grep -q "S3 DONE" logs/s3.log; do sleep 30; done
PY=~/MicroduckLab/.venvs/vision-sim/bin/python
$PY why17.py off c3f cmb > logs/why_off.txt 2>&1
INV=1 $PY draw17.py off c3f 3 > logs/draw_c3f.txt 2>&1
INV=1 $PY draw17.py off cmb 3 > logs/draw_cmb.txt 2>&1
echo S4 DONE
