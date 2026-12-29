#!/bin/zsh
# T13c pilot (old twin seeds 1001-1006 only; 1007/1008 = twin-val): mix recipe test before the new recordings.
cd /Users/samsung-pc/MicroduckLab/nav_work/nav/t13c
PY=/Users/samsung-pc/MicroduckLab/.venvs/vision-sim/bin/python
B=(INIT=Be7f DEV=mps POOL=3 TORCH_THREADS=2 EXTRA_DIRS=data/datagen_t7f:data/datagen_t7t OLD_PER_EPOCH=45 GEN_PER_EPOCH=45 TWIN_DIRS=data/twin_t13c_tr TWIN_STEP=2 MAX_LR=2e-4)
env $B $PY train_t13c.py Ct13p1 4 > logs/train_Ct13p1.log 2>&1; echo "p1 rc $? $(date +%T)"
env $B KD_W=1 $PY train_t13c.py Ct13p2 4 > logs/train_Ct13p2.log 2>&1; echo "p2 rc $? $(date +%T)"
$PY val_13c.py Ct13p1 Ct13p2 Ct13p1:ep1 Ct13p2:ep1 > logs/val_pilot.log 2>&1; tail -4 logs/val_pilot.log
echo PILOT DONE
