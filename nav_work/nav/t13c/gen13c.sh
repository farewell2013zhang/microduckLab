#!/bin/zsh
# T13c (user 2026-12-08: no twin pixels in training): datagen seeds 6000-6099 = twin failure modes from the generator, 2 streams.
cd /Users/samsung-pc/MicroduckLab/vision-sim
df -h / | tail -1
PY=/Users/samsung-pc/MicroduckLab/.venvs/vision-sim/bin/python
($PY datagen.py data/datagen_t13c $(seq -s ' ' 6000 6049) > /Users/samsung-pc/MicroduckLab/nav_work/nav/t13c/logs/gen_a.log 2>&1) &
($PY datagen.py data/datagen_t13c $(seq -s ' ' 6050 6099) > /Users/samsung-pc/MicroduckLab/nav_work/nav/t13c/logs/gen_b.log 2>&1) &
wait
echo GEN DONE
