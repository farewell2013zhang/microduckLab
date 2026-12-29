#!/bin/zsh
# T13e: sim-only retrain from Be7f with camera-step error randomisation (GEOX) and exposure/saturation/contrast extras (AUGX);
# more photo-texture gen scenes (GEN_PER_EPOCH 90). No twin pixels in training (TWIN_DIRS=data/no_twin).
# Selection rule (fixed before results, as T13c): eligible = simval, genval, t7tval each >= Be7f - 0.005 (Be7f .8749/.7464/.3683);
# pick max twinval (1007/1008/1024/1025 clips, never trained); none eligible -> max of the smallest delta.
cd /Users/samsung-pc/MicroduckLab/nav_work/nav/t13e
PY=/Users/samsung-pc/MicroduckLab/.venvs/vision-sim/bin/python
df -h / | tail -1
B=(INIT=Be7f DEV=mps POOL=4 TORCH_THREADS=2 EXTRA_DIRS=data/datagen_t7f:data/datagen_t7t:data/datagen_t13c OLD_PER_EPOCH=45 GEN_PER_EPOCH=90 TWIN_DIRS=data/no_twin TWIN_STEP=2 MAX_LR=2e-4 KD_W=1)
env $B GEOX=1 AUGX=1 $PY train_t13e.py Et13e1 4 > logs/train_Et13e1.log 2>&1; echo "e1 rc $? $(date +%T)"
TWIN_VAL=data/twin_t13c_val $PY val_13e.py Et13e1:ep1 Et13e1:ep2 Et13e1 > logs/val_e1.log 2>&1; cat logs/val_e1.log
env $B GEOX=1 $PY train_t13e.py Et13e2 4 > logs/train_Et13e2.log 2>&1; echo "e2 rc $? $(date +%T)"
TWIN_VAL=data/twin_t13c_val $PY val_13e.py Et13e2:ep1 Et13e2:ep2 Et13e2 > logs/val_e2.log 2>&1; cat logs/val_e2.log
df -h / | tail -1
echo RUNE DONE
