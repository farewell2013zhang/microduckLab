#!/bin/zsh
# t53c/qf.sh: FROZEN T53 full evaluation (eval53.FROZEN53): tune then held (2 workers each), post53 per set, wrong-frame drawings.
# Marker logs/QF.DONE | logs/QF.FAIL
cd /Users/samsung-pc/MicroduckLab/nav_work/nav/t53c; PY=/Users/samsung-pc/MicroduckLab/.venvs/vision-sim/bin/python; L=logs
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
rm -f $L/QF.DONE $L/QF.FAIL; fail() { echo "FAIL at $1 $(date)" > $L/QF.FAIL; exit 1; }
df -h / | tail -1 > $L/qf.out
for S in tune held; do
  ( nice -n 19 $PY eval53.py run 0 $S > $L/e53_${S}0.log 2>&1 ) & p1=$!
  ( nice -n 19 $PY eval53.py run 1 $S > $L/e53_${S}1.log 2>&1 ) & p2=$!
  wait $p1 || fail run$S; wait $p2 || fail run$S
  df -h / | tail -1 >> $L/qf.out
done
ls out/eval53/*.fail >/dev/null 2>&1 && fail chunk
for S in tune held; do ( nice -n 19 $PY post53.py $S > $L/post53_$S.log 2>&1 ) || echo "post53 $S nonzero exit" >> $L/qf.out; done
( nice -n 19 $PY drawall53.py > $L/drawall53.log 2>&1 ) || fail drawall
echo "DONE $(date)" > $L/QF.DONE
