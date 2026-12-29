#!/bin/zsh
# T13c final variants (after recordings + slicing): Be7f -> mixed data, twin = old 1001-1006 + new 1010-1023 (950 clips/epoch,
# ~35 % of frames), sim = t7f all + t7t (minus 6 val) + old 45 + gen 45 (minus 6 val); MPS; distillation to Be7f on sim samples.
# Selection rule (fixed before any result): eligible = simval, genval, t7tval each >= Be7f - 0.005; pick max twinval.
cd /Users/samsung-pc/MicroduckLab/nav_work/nav/t13c
until grep -q "CONV DONE" conv_all.log; do sleep 30; done
PY=/Users/samsung-pc/MicroduckLab/.venvs/vision-sim/bin/python
df -h / | tail -1
B=(INIT=Be7f DEV=mps POOL=4 TORCH_THREADS=2 EXTRA_DIRS=data/datagen_t7f:data/datagen_t7t OLD_PER_EPOCH=45 GEN_PER_EPOCH=45 TWIN_DIRS=data/twin_t13c_tr:data/twin_t13c TWIN_PER_EPOCH=950 TWIN_STEP=2 MAX_LR=2e-4)
env $B KD_W=1 $PY train_t13c.py Ct13f1 5 > logs/train_Ct13f1.log 2>&1; echo "f1 rc $? $(date +%T)"
$PY val_13c.py Ct13f1 Ct13f1:ep2 Ct13f1:ep3 Be7f > logs/val_f1.log 2>&1; cat logs/val_f1.log
env $B KD_W=3 $PY train_t13c.py Ct13f2 5 > logs/train_Ct13f2.log 2>&1; echo "f2 rc $? $(date +%T)"
$PY val_13c.py Ct13f2 Ct13f2:ep2 Ct13f2:ep3 > logs/val_f2.log 2>&1; cat logs/val_f2.log
echo TRAIN DONE
