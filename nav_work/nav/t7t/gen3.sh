#!/bin/zsh
# T7t3: mild-look, big-plain-mover scenes 5100-5159 (one stream)
cd /Users/samsung-pc/MicroduckLab/vision-sim
df -h / | tail -1
/Users/samsung-pc/MicroduckLab/.venvs/vision-sim/bin/python datagen.py data/datagen_t7t $(seq -s ' ' 5100 5159) > /Users/samsung-pc/MicroduckLab/nav_work/nav/t7t/logs/gen3.log 2>&1
echo done > /Users/samsung-pc/MicroduckLab/nav_work/nav/t7t/logs/gen3.done
