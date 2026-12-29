#!/bin/zsh
cd /Users/samsung-pc/MicroduckLab/nav_work/nav/t7f
(/Users/samsung-pc/MicroduckLab/.venvs/vision-sim/bin/python epi_eval2.py held sensor > logs/held.log 2>&1; /Users/samsung-pc/MicroduckLab/.venvs/vision-sim/bin/python epi_eval2.py t7r_l_s8 sensor > logs/s8.log 2>&1) &
(/Users/samsung-pc/MicroduckLab/.venvs/vision-sim/bin/python epi_eval2.py photo_old sensor > logs/photo.log 2>&1; /Users/samsung-pc/MicroduckLab/.venvs/vision-sim/bin/python epi_eval2.py t7t_l_s9 sensor > logs/s9.log 2>&1) &
wait
echo ALLDONE > logs/run_a.done
