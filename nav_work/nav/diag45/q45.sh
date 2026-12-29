#!/bin/zsh
# diag45/q45.sh: pose45 -> depth45 -> look45 -> full45 for the 3 t42v runs. Marker logs/Q45.DONE | logs/Q45.FAIL
N=/Users/samsung-pc/MicroduckLab/nav_work/nav; cd $N/diag45; PY=/Users/samsung-pc/MicroduckLab/.venvs/vision-sim/bin/python
export OMP_NUM_THREADS=1 MUJOCO_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 HS=1
rm -f logs/Q45.DONE logs/Q45.FAIL
for s in 217 218 233; do T=t42v_l_s$s
  [ -f $N/seg44/seg/$T.seg44.npz ] || nice -n 19 $PY $N/seg44/render44.py $T >> logs/q45.log 2>&1 || { echo "render $T" > logs/Q45.FAIL; exit 1; }
  for st in pose45 depth45 look45 full45; do
    nice -n 19 $PY $st.py $T >> logs/q45.log 2>logs/$st.$T.err || { echo "$st $T" > logs/Q45.FAIL; exit 1; }
  done
done
echo "DONE $(date)" > logs/Q45.DONE
