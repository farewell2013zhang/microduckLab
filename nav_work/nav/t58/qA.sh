#!/bin/zsh
# t58/qA.sh: probe (6 variants, 20 chunks) -> probe tables fixed + old truth -> identity check -> PROBE.DONE -> T47 / T53n rescoring on fixed + old
# truth -> V1w full eval (tune, seen233, clean54 + splits) fixed + old. Markers logs/QA.DONE | logs/QA.FAIL (logs/PROBE.DONE after the probe stage).
setopt nonomatch
D=/Users/samsung-pc/MicroduckLab/nav_work/nav/t58; N=/Users/samsung-pc/MicroduckLab/nav_work/nav; cd $D; PY=/Users/samsung-pc/MicroduckLab/.venvs/vision-sim/bin/python
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MUJOCO_NUM_THREADS=1
rm -f logs/QA.DONE logs/QA.FAIL; L=logs/qA.log; PIDS=()
fail() { echo "FAIL $* $(date)" > logs/QA.FAIL; for p in $PIDS; do pkill -P $p 2>/dev/null; kill $p 2>/dev/null; done; exit 1; }
trap 'fail trapped signal' INT TERM
( while sleep 120; do
    [ -f logs/QA.DONE -o -f logs/QA.FAIL ] && exit 0
    n=$(find logs out/sets res draw -newermt "-30 minutes" -type f 2>/dev/null | wc -l)
    [ $n -eq 0 ] && { echo "FAIL watchdog no progress 30 min $(date)" > logs/QA.FAIL; pkill -f "t58/evalrun58.py"; pkill -f "evalrun58.py"; pkill -f "postset.py"; kill $$; exit 1; }
  done ) &
WD=$!
df -h / | tail -1 > $L; date >> $L
# ---- probe (skipped on resume when logs/PROBE.DONE exists)
if [ ! -f logs/PROBE.DONE ]; then
PCH=t42v_l_s217:126,t42v_l_s217:3870,t42v_l_s217:8641,t42v_l_s218:2506,t42v_l_s233:2464,t42v_l_s233:7158,t42v_l_s233:7319,t42v_l_s233:10302,t42v_l_s233:2144,t42v_l_s233:9553,t54a_l_s270:5567,t54a_l_s270:6821,t54b_l_s271:1439,t54b_l_s271:1964,t54b_l_s271:5215,t54b_l_s271:8742,t54b_l_s271:412,t54b_l_s271:2083,t54b_l_s271:7034,t42v_l_s217:7405
PT=(t42v_l_s217 t42v_l_s218 t42v_l_s233 t54a_l_s270 t54b_l_s271); VARS=(V1w V1w+W1 V1w+W2b V1w+W1+W2b V1w+W2 V1w+W1+W2)
for v in $VARS; do
  ( CHUNKS=$PCH nice -n 19 $PY evalrun58.py $v 0 2 probe $PT > logs/probe_${v}_0.log 2>&1 ) & p1=$!; PIDS=($p1)
  ( CHUNKS=$PCH nice -n 19 $PY evalrun58.py $v 1 2 probe $PT > logs/probe_${v}_1.log 2>&1 ) & p2=$!; PIDS+=($p2)
  wait $p1 || fail probe run $v; wait $p2 || fail probe run $v
  ls out/sets/probe/$v/*.fail >/dev/null 2>&1 && fail probe chunk $v
  echo "probe $v done $(date)" >> $L; df -h / | tail -1 >> $L
done
$PY prb58.py probe $VARS > logs/prb_probe.out 2>&1 || fail prb fixed
TRUTH=old $PY prb58.py probe $VARS > logs/prb_probe_old.out 2>&1 || fail prb old
$PY idcheck58.py >> $L 2>&1 || fail idcheck
echo "probe tables done $(date)" >> $L; date > logs/PROBE.DONE
fi
# ---- T47 / T53n rescoring (symlinked read-only chunk dirs)
mkdir -p out/sets/tune out/sets/seen233 out/sets/clean54
ln -sfn $N/t53/e47/out/eval47 out/sets/tune/T47; ln -sfn $N/t53/e47/out/eval47 out/sets/seen233/T47; ln -sfn $N/t53d/out/sets/clean54/T47 out/sets/clean54/T47
for s in tune seen233 clean54; do ln -sfn $N/t53d/out/sets/$s/T53n out/sets/$s/T53n; done
typeset -A ST; ST[tune]="t42v_l_s217 t42v_l_s218"; ST[seen233]="t42v_l_s233"; ST[clean54]="t54a_l_s270 t54b_l_s271 t54c_l_s272 t54d_l_s275 t54e_l_s276"
mksplit() {  # $1 det: clean54 n/s/p symlinks
  local dd=$1 sp nm t f ts
  for sp in "clean54n t54a_l_s270 t54b_l_s271 t54c_l_s272" "clean54s t54d_l_s275" "clean54p t54e_l_s276"; do
    ts=(${=sp}); nm=$ts[1]; mkdir -p out/sets/$nm/$dd
    for t in $ts[2,-1]; do for f in out/sets/clean54/$dd/${t}_*.pkl; do ln -sf $f(:A) out/sets/$nm/$dd/${f:t}; done; done
  done
}
post() {  # $1 set $2 det: fixed + old truth
  local s=$1 c=$2 TAGS
  case $s in clean54n) TAGS=(t54a_l_s270 t54b_l_s271 t54c_l_s272);; clean54s) TAGS=(t54d_l_s275);; clean54p) TAGS=(t54e_l_s276);; *) TAGS=(${=ST[$s]});; esac
  nice -n 19 $PY postset.py $s $c $TAGS > logs/post_${s}_${c}.log 2>&1 || fail post $s $c
  TRUTH=old nice -n 19 $PY postset.py $s $c $TAGS > logs/post_${s}_${c}_old.log 2>&1 || fail post old $s $c
}
for c in T47 T53n; do
  mksplit $c
  for s in tune seen233 clean54 clean54n clean54s clean54p; do post $s $c; done
  echo "rescore $c done $(date)" >> $L
done
# ---- V1w full eval
for s in tune seen233 clean54; do
  TAGS=(${=ST[$s]})
  ( nice -n 19 $PY evalrun58.py V1w 0 2 $s $TAGS > logs/set_${s}_V1w_0.log 2>&1 ) & p1=$!; PIDS=($p1)
  ( nice -n 19 $PY evalrun58.py V1w 1 2 $s $TAGS > logs/set_${s}_V1w_1.log 2>&1 ) & p2=$!; PIDS+=($p2)
  wait $p1 || fail run $s V1w; wait $p2 || fail run $s V1w
  ls out/sets/$s/V1w/*.fail >/dev/null 2>&1 && fail chunk $s V1w
  echo "$s V1w run done $(date)" >> $L; df -h / | tail -1 >> $L
  post $s V1w
done
mksplit V1w; for s in clean54n clean54s clean54p; do post $s V1w; done
$PY cmp58.py T47 T53n V1w > /dev/null 2>&1 || fail cmp
kill $WD 2>/dev/null
echo "DONE $(date)" > logs/QA.DONE
