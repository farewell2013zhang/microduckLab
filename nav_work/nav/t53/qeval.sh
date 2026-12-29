#!/bin/zsh
# t53/qeval.sh: step 1 evaluation on the fixed frames (t53/runs), 1 cm truth (t53/seg), exclusion only camera-inside-box.
# T47 dirty chunks (2 workers) -> T51 dirty chunks tune+held (2 workers) -> post: T47 via e47r/post47r.py, T51 via e51/eval51.py post.
# Marker logs/QEVAL.DONE | logs/QEVAL.FAIL
cd /Users/samsung-pc/MicroduckLab/nav_work/nav/t53; PY=/Users/samsung-pc/MicroduckLab/.venvs/vision-sim/bin/python; L=logs
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
rm -f $L/QEVAL.DONE $L/QEVAL.FAIL; fail() { echo "FAIL at $1 $(date)" > $L/QEVAL.FAIL; exit 1; }
df -h /Users/samsung-pc | tail -1 > $L/qeval.out
( cd e47 && nice -n 19 $PY eval47.py run 0 > ../$L/e47_run0.log 2>&1 ) & p1=$!
( cd e47 && nice -n 19 $PY eval47.py run 1 > ../$L/e47_run1.log 2>&1 ) & p2=$!
wait $p1 || fail e47run0; wait $p2 || fail e47run1
ls e47/out/eval47/*.fail >/dev/null 2>&1 && fail e47chunk
for S in tune held; do
  ( cd e51 && nice -n 19 $PY eval51.py run 0 $S > ../$L/e51_${S}0.log 2>&1 ) & p1=$!
  ( cd e51 && nice -n 19 $PY eval51.py run 1 $S > ../$L/e51_${S}1.log 2>&1 ) & p2=$!
  wait $p1 || fail e51run$S; wait $p2 || fail e51run$S
done
ls e51/out/eval51/*.fail >/dev/null 2>&1 && fail e51chunk
df -h /Users/samsung-pc | tail -1 >> $L/qeval.out
for S in tune held; do
  ( cd e47r && nice -n 19 $PY post47r.py $S > ../$L/post47r_$S.log 2>&1 ) || fail post47r$S
  ( cd e51 && nice -n 19 $PY eval51.py post $S > ../$L/post51_$S.log 2>&1 ) || fail post51$S
done
echo "DONE $(date)" > $L/QEVAL.DONE
