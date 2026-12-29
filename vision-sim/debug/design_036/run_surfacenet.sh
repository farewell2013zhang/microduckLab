#!/bin/zsh
# 036 step 3b: upright SurfaceNet. Same recipe as models/sideways/single_w32 (seeds 21/22, 2400+600 clips, width 32, 30 epochs).
P=~/MicroduckLab/.venvs/vision-sim/bin/python
cd ~/MicroduckLab/vision-sim
$P gen_concepts.py --clips 2400 --out data/concepts/train --seed 21 || exit 1
$P gen_concepts.py --clips 600 --out data/concepts/val --seed 22 || exit 1
echo GEN_DONE
$P train_concepts.py --data data/concepts --out models/single_w32 --width 32 --epochs 30 || exit 1
echo SURFACENET_DONE
