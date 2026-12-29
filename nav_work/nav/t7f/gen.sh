#!/bin/zsh
cd /Users/samsung-pc/MicroduckLab/vision-sim
(/Users/samsung-pc/MicroduckLab/.venvs/vision-sim/bin/python datagen.py data/datagen_t7f $(seq -s ' ' 4000 4044) > /Users/samsung-pc/MicroduckLab/nav_work/nav/t7f/logs/gen_a.log 2>&1) &
(/Users/samsung-pc/MicroduckLab/.venvs/vision-sim/bin/python datagen.py data/datagen_t7f $(seq -s ' ' 4045 4089) > /Users/samsung-pc/MicroduckLab/nav_work/nav/t7f/logs/gen_b.log 2>&1) &
wait
echo done > /Users/samsung-pc/MicroduckLab/nav_work/nav/t7f/logs/gen.done
