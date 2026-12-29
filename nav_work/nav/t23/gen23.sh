#!/bin/zsh
# t23/gen23.sh: T23 training scenes (fresh seeds; deleted after training): gen 3600-3659, hard 2600-2659 (120), val 3990-3993 + 2990-2993.
# 2 processes (each datagen process holds ~2.2 GB; 4 in parallel swapped the 8 GB machine).
cd /Users/samsung-pc/MicroduckLab/nav_work/nav/t23
PY=/Users/samsung-pc/MicroduckLab/.venvs/vision-sim/bin/python
df -h ~ | tail -1
free=$(df -g ~ | tail -1 | awk '{print $4}'); [ "$free" -lt 8 ] && { echo "disk low ($free GB), stop"; exit 1; }
S=($(seq 3600 3659) $(seq 2600 2659))
A=(); B=(); i=0
for s in $S; do case $((i % 2)) in 0) A+=($s);; 1) B+=($s);; esac; i=$((i+1)); done
(OMP_NUM_THREADS=1 $PY datagen_t23.py data/val 3990 3991 3992 3993 > logs/gen_val.log 2>&1; OMP_NUM_THREADS=1 $PY datagen_t23.py data/train $A > logs/gen_A.log 2>&1) &
(OMP_NUM_THREADS=1 $PY datagen_t23.py data/val 2990 2991 2992 2993 > logs/gen_val2.log 2>&1; OMP_NUM_THREADS=1 $PY datagen_t23.py data/train $B > logs/gen_B.log 2>&1) &
wait
df -h ~ | tail -1
echo GEN23 DONE
