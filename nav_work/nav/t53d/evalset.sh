#!/bin/zsh
# t53d/evalset.sh NAME NW DETS TAG [TAG ...]: ONE command for a recording list. DETS e.g. "T47 T53 T53b". NW = parallel heavy workers (1 or 2).
# Preflight (inputs present), per DET: evalrun (NW workers) -> postset (scorer + drawings), then cmpset table res/sets/cmp_NAME.md.
# Marker logs/SET_NAME.DONE | logs/SET_NAME.FAIL.  Example: ./evalset.sh clean54 2 "T47 T53 T53b" t54_l_s301 t54_l_s302
cd /Users/samsung-pc/MicroduckLab/nav_work/nav/t53d; PY=/Users/samsung-pc/MicroduckLab/.venvs/vision-sim/bin/python; N=/Users/samsung-pc/MicroduckLab/nav_work/nav
NAME=$1; NW=$2; DETS=(${=3}); shift 3; TAGS=($@); L=logs/set_$NAME.log
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
rm -f logs/SET_$NAME.DONE logs/SET_$NAME.FAIL; fail() { echo "FAIL at $1 $(date)" > logs/SET_$NAME.FAIL; exit 1; }
df -h / | tail -1 > $L
for t in $TAGS; do for p in $N/diag45/out/$t.pose45.npz $N/diag45/out/$t.cases45.json $N/diag45/out/$t.depth45.npz $N/t53/seg/$t.seg44.npz $N/t53/runs/${t}_frames $N/t53/runs/$t.mover.txt; do
  [ -e $p ] || { echo "missing input $p" >> $L; fail preflight; }; done; done
for d in $DETS; do
  if [ $NW = 2 ]; then
    ( nice -n 19 $PY evalrun.py $d 0 2 $NAME $TAGS > logs/set_${NAME}_${d}_0.log 2>&1 ) & p1=$!
    ( nice -n 19 $PY evalrun.py $d 1 2 $NAME $TAGS > logs/set_${NAME}_${d}_1.log 2>&1 ) & p2=$!
    wait $p1 || fail run$d; wait $p2 || fail run$d
  else nice -n 19 $PY evalrun.py $d 0 1 $NAME $TAGS > logs/set_${NAME}_${d}_0.log 2>&1 || fail run$d; fi
  ls out/sets/$NAME/$d/*.fail >/dev/null 2>&1 && fail chunk$d
  df -h / | tail -1 >> $L
  nice -n 19 $PY postset.py $NAME $d $TAGS > logs/set_${NAME}_${d}_post.log 2>&1 || fail post$d
done
$PY cmpset.py $NAME $DETS >> $L 2>&1 || fail cmp
echo "DONE $(date)" > logs/SET_$NAME.DONE
