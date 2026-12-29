#!/bin/zsh
# t57/qfull.sh "CAND1 CAND2": full eval (tune, seen233, clean54 + n/s/p splits) of the candidates, 2 workers, post51 scorer + drawings of every
# wrong frame, newly missed segments vs T53n, cmp57 table. Markers logs/QFULL.DONE | logs/QFULL.FAIL. Never touches t53d outputs.
setopt nonomatch
D=/Users/samsung-pc/MicroduckLab/nav_work/nav/t57; cd $D; PY=/Users/samsung-pc/MicroduckLab/.venvs/vision-sim/bin/python; N=/Users/samsung-pc/MicroduckLab/nav_work/nav
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MUJOCO_NUM_THREADS=1
CANDS=(${=1}); rm -f logs/QFULL.DONE logs/QFULL.FAIL; L=logs/qfull.log; PIDS=()
fail() { echo "FAIL $* $(date)" > logs/QFULL.FAIL; for p in $PIDS; do pkill -P $p 2>/dev/null; kill $p 2>/dev/null; done; exit 1; }
trap 'fail trapped signal' INT TERM
( while sleep 120; do
    [ -f logs/QFULL.DONE -o -f logs/QFULL.FAIL ] && exit 0
    n=$(find logs out/sets draw/sets res/sets -newermt "-30 minutes" -type f 2>/dev/null | wc -l)
    [ $n -eq 0 ] && { echo "FAIL watchdog no progress 30 min $(date)" > logs/QFULL.FAIL; pkill -f "evalrun57.py"; pkill -f "postset.py"; kill $$; exit 1; }
  done ) &
WD=$!
typeset -A ST; ST[tune]="t42v_l_s217 t42v_l_s218"; ST[seen233]="t42v_l_s233"; ST[clean54]="t54a_l_s270 t54b_l_s271 t54c_l_s272 t54d_l_s275 t54e_l_s276"
typeset -A RF; RF[tune]=$N/t53d/out/sets/tune/T53n; RF[seen233]=$N/t53d/out/sets/seen233/T53n; RF[clean54]=$N/t53d/out/sets/clean54/T53n
df -h / | tail -1 > $L; date >> $L
for s in tune seen233 clean54; do
  TAGS=(${=ST[$s]})
  for c in $CANDS; do
    ( nice -n 19 $PY evalrun57.py $c 0 2 $s $TAGS > logs/set_${s}_${c}_0.log 2>&1 ) & p1=$!; PIDS=($p1)
    ( nice -n 19 $PY evalrun57.py $c 1 2 $s $TAGS > logs/set_${s}_${c}_1.log 2>&1 ) & p2=$!; PIDS+=($p2)
    wait $p1 || fail run $s $c; wait $p2 || fail run $s $c
    ls out/sets/$s/$c/*.fail >/dev/null 2>&1 && fail chunk $s $c
    echo "$s $c run done $(date)" >> $L; df -h / | tail -1 >> $L
    nice -n 19 $PY postset.py $s $c $TAGS > logs/set_${s}_${c}_post.log 2>&1 || fail post $s $c
    nice -n 19 $PY miss57.py $s $c ${RF[$s]} $TAGS >> $L 2>&1 || fail miss $s $c
    echo "$s $c post done $(date)" >> $L
  done
done
for c in $CANDS; do
  for sp in "clean54n t54a_l_s270 t54b_l_s271 t54c_l_s272" "clean54s t54d_l_s275" "clean54p t54e_l_s276"; do
    set -- ${=sp}; nm=$1; shift; mkdir -p out/sets/$nm/$c
    for t in $@; do for f in out/sets/clean54/$c/${t}_*.pkl; do ln -sf $D/$f out/sets/$nm/$c/${f:t}; done; done
    nice -n 19 $PY postset.py $nm $c $@ > logs/set_${nm}_${c}_post.log 2>&1 || fail post $nm $c
  done
done
$PY cmp57.py $CANDS >> $L 2>&1 || fail cmp
kill $WD 2>/dev/null
echo "DONE $(date)" > logs/QFULL.DONE
