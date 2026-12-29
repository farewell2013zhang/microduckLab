#!/bin/zsh
# t23/run_t23.sh NAME INIT SEED: train one T23 prior-channel variant, 5 epochs, same recipe for both (HANDOFF design). One at a time
# (memory: 8 GB machine).
cd /Users/samsung-pc/MicroduckLab/nav_work/nav/t23
PY=/Users/samsung-pc/MicroduckLab/.venvs/vision-sim/bin/python
df -h ~ | tail -1
free=$(df -g ~ | tail -1 | awk '{print $4}'); [ "$free" -lt 8 ] && { echo "disk low ($free GB), stop"; exit 1; }
B=(DEV=mps POOL=4 TORCH_THREADS=2 EXTRA_DIRS=data/datagen_t7f:data/datagen_t7t:data/datagen_t13c OLD_PER_EPOCH=45 GEN_PER_EPOCH=90 MAX_LR=2e-4 KD_W=1 GEOX=1 AUGX=1 GEO_P=.3 GEO_A=.15 GEO_N=.3 FRAME_STEP_OLD=6 L_CLIP=32 CLIPS_PER_SCENE=2)
t0=$(date +%s)
env $B INIT=$2 SEED=$3 $PY train_t23.py $1 5 > logs/train_$1.log 2>&1; rc=$?
echo "train $1 rc $rc minutes $(( ($(date +%s) - t0) / 60 )) $(date +%T)"
df -h ~ | tail -1
echo RUNT23 $1 DONE
