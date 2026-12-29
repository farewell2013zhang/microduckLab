#!/bin/zsh
# T13c after the user's change (no twin pixels in training): Be7f -> sim-only mix with datagen_t13c (6000-6093; 6094-6099 val)
# + t7f all + t7t (minus 6 val) + old 45 + gen 45 (minus 6 val); MPS. G0 plain, G1 distillation to Be7f (KD_W 1).
# Selection rule (fixed before results): eligible = simval, genval, t7tval each >= Be7f - 0.005; pick max twinval (held-out twin
# recordings 1007/1008/1024/1025, never trained); none eligible -> max of the smallest delta.
cd /Users/samsung-pc/MicroduckLab/nav_work/nav/t13c
until grep -q "GEN DONE" gen.out; do sleep 30; done
PY=/Users/samsung-pc/MicroduckLab/.venvs/vision-sim/bin/python
df -h / | tail -1
B=(INIT=Be7f DEV=mps POOL=4 TORCH_THREADS=2 EXTRA_DIRS=data/datagen_t7f:data/datagen_t7t:data/datagen_t13c OLD_PER_EPOCH=45 GEN_PER_EPOCH=45 TWIN_DIRS=data/no_twin TWIN_STEP=2 MAX_LR=2e-4)
env $B $PY train_t13c.py Ct13g0 5 > logs/train_Ct13g0.log 2>&1; echo "g0 rc $? $(date +%T)"
env $B KD_W=1 $PY train_t13c.py Ct13g1 5 > logs/train_Ct13g1.log 2>&1; echo "g1 rc $? $(date +%T)"
TWIN_VAL=data/twin_t13c_val $PY val_13c.py Be7f Ct13g0 Ct13g0:ep2 Ct13g1 Ct13g1:ep2 > logs/val_g.log 2>&1; cat logs/val_g.log
echo FINAL2 DONE
