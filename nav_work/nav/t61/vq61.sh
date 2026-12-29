#!/bin/zsh
cd /Users/samsung-pc/MicroduckLab/nav_work/nav/t61; PY=/Users/samsung-pc/MicroduckLab/.venvs/vision-sim/bin/python
rm -f logs/VQ61.DONE
$PY video61.py yard61 C12_S3 y61a_l_s601 100 220
$PY video61.py yard61 C12_S3 y61b_l_s602 70 345
$PY video61.py yard61 C12_S3 y61h_l_s608 730 1060
$PY video61.py yard61 C12_S3 y61f_l_s606 60 130
$PY video61.py yard61 C12_S3 y61e_l_s605 100 250
$PY video61.py yard61 C12_S3+S4 y61a_l_s601 110 140
echo DONE > logs/VQ61.DONE
