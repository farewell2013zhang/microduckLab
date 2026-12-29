#!/bin/zsh
cd /Users/samsung-pc/MicroduckLab/nav_work/nav/t61; PY=/Users/samsung-pc/MicroduckLab/.venvs/vision-sim/bin/python
$PY vidsim61.py out/sets/sim/C12_S3 vs59seq_carpet_rolling_s300 40 140 draw/videos/sim_carpet_C12_S3_vs_NEW.mp4 /Users/samsung-pc/MicroduckLab/nav_work/nav/t59/out/sets/sim/NEW
$PY vidsim61.py out/sets/fresh59/C12_S3 t59c_l_s282 6240 6290 draw/videos/twin_s282_6240_C12_S3_false_vs_NEW.mp4 /Users/samsung-pc/MicroduckLab/nav_work/nav/t59/out/sets/fresh59/NEW
$PY vidsim61.py out/sets/fresh59/C12_S3 t59a_l_s280 5895 5955 draw/videos/twin_s280_5895_C12_S3_lost_vs_NEW.mp4 /Users/samsung-pc/MicroduckLab/nav_work/nav/t59/out/sets/fresh59/NEW
$PY vidsim61.py out/sets/fresh59/C12 t59c_l_s282 9955 9980 draw/videos/twin_s282_9955_C12_false_vs_NEW.mp4 /Users/samsung-pc/MicroduckLab/nav_work/nav/t59/out/sets/fresh59/NEW
echo DONE > logs/VQ61B.DONE
