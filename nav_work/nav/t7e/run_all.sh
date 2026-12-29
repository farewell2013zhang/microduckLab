#!/bin/zsh
P=/Users/samsung-pc/MicroduckLab/.venvs/vision-sim/bin/python
cd /Users/samsung-pc/MicroduckLab/nav_work/nav/t7e
mkdir -p logs
($P epi_eval.py held sensor > logs/held_sensor.log 2>&1; $P epi_eval.py t7r_l_s8 sensor > logs/s8_sensor.log 2>&1; $P epi_eval.py t7r_l_s8 truth > logs/s8_truth.log 2>&1; $P epi_eval.py photo_old truth > logs/photo_truth.log 2>&1) &
($P epi_eval.py photo_old sensor > logs/photo_sensor.log 2>&1; $P epi_eval.py t7t_l_s9 sensor > logs/s9_sensor.log 2>&1; $P epi_eval.py t7t_l_s9 truth > logs/s9_truth.log 2>&1) &
wait
