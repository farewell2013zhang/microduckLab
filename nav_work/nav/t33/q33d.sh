#!/bin/zsh
cd /Users/samsung-pc/MicroduckLab/nav_work/nav/t33
N=/Users/samsung-pc/MicroduckLab/nav_work/nav
( /Users/samsung-pc/MicroduckLab/.venvs/vision-sim/bin/python diag33.py twin Be7f $N/t19/cache_real c3c > res/diag_Be7f_twin.txt 2>&1 ) &
( /Users/samsung-pc/MicroduckLab/.venvs/vision-sim/bin/python diag33.py sim Be7f $N/t31/cache E > res/diag_Be7f_sim_E.txt 2>&1 ) &
wait
echo Q33D DONE > logs/q33d.done
