#!/bin/zsh
# T7t: style-diverse training scenes 5000-5089 (one stream: another heavy job may share the Mac)
cd /Users/samsung-pc/MicroduckLab/vision-sim
df -h / | tail -1
/Users/samsung-pc/MicroduckLab/.venvs/vision-sim/bin/python datagen.py data/datagen_t7t $(seq -s ' ' 5000 5089) > /Users/samsung-pc/MicroduckLab/nav_work/nav/t7t/logs/gen.log 2>&1
echo done > /Users/samsung-pc/MicroduckLab/nav_work/nav/t7t/logs/gen.done
