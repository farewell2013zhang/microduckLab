#!/bin/zsh
# T13b trial: Bt13a = Be7f fine-tuned 4 epochs on twin clips (seeds 1001-1008) + sim mix (t7f all, old 20, gen 20).
cd /Users/samsung-pc/MicroduckLab/nav_work/nav/t7f
until grep -q "BATCH DONE" /Users/samsung-pc/MicroduckLab/nav_work/nav/t13b/batch2.log; do sleep 20; done
df -h / | tail -1; echo "train start $(date)"
env INIT=Be7f POOL=3 TORCH_THREADS=4 EXTRA_DIRS=data/datagen_t7f OLD_PER_EPOCH=20 GEN_PER_EPOCH=20 TWIN_STEP=2 MAX_LR=3e-4 \
  /Users/samsung-pc/MicroduckLab/.venvs/vision-sim/bin/python ../t13b/train_t13b.py Bt13a 4 > ../t13b/logs/train_Bt13a.log 2>&1
echo "train done rc $? $(date)"
