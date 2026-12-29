#!/bin/zsh
# t58/qB.sh "CAND1 CAND2": waits for logs/QA.DONE, then full eval of the candidates (tune, seen233, clean54 + n/s/p splits), scoring on fixed + old
# truth, newly missed segments vs V1w, cmp58 table, video decode check. Markers logs/QB.DONE | logs/QB.FAIL.
setopt nonomatch
D=/Users/samsung-pc/MicroduckLab/nav_work/nav/t58; cd $D; PY=/Users/samsung-pc/MicroduckLab/.venvs/vision-sim/bin/python
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MUJOCO_NUM_THREADS=1
CANDS=(${=1}); rm -f logs/QB.DONE logs/QB.FAIL; L=logs/qB.log; PIDS=()
fail() { echo "FAIL $* $(date)" > logs/QB.FAIL; for p in $PIDS; do pkill -P $p 2>/dev/null; kill $p 2>/dev/null; done; exit 1; }
trap 'fail trapped signal' INT TERM
echo "waiting for QA $(date)" > $L
while [ ! -f logs/QA.DONE ]; do [ -f logs/QA.FAIL ] && fail QA failed; sleep 60; done
( while sleep 120; do
    [ -f logs/QB.DONE -o -f logs/QB.FAIL ] && exit 0
    n=$(find logs out/sets res draw -newermt "-30 minutes" -type f 2>/dev/null | wc -l)
    [ $n -eq 0 ] && { echo "FAIL watchdog no progress 30 min $(date)" > logs/QB.FAIL; pkill -f "evalrun58.py"; pkill -f "postset.py"; kill $$; exit 1; }
  done ) &
WD=$!
df -h / | tail -1 >> $L; date >> $L
typeset -A ST; ST[tune]="t42v_l_s217 t42v_l_s218"; ST[seen233]="t42v_l_s233"; ST[clean54]="t54a_l_s270 t54b_l_s271 t54c_l_s272 t54d_l_s275 t54e_l_s276"
post() {
  local s=$1 c=$2 TAGS
  case $s in clean54n) TAGS=(t54a_l_s270 t54b_l_s271 t54c_l_s272);; clean54s) TAGS=(t54d_l_s275);; clean54p) TAGS=(t54e_l_s276);; *) TAGS=(${=ST[$s]});; esac
  nice -n 19 $PY postset.py $s $c $TAGS > logs/post_${s}_${c}.log 2>&1 || fail post $s $c
  TRUTH=old nice -n 19 $PY postset.py $s $c $TAGS > logs/post_${s}_${c}_old.log 2>&1 || fail post old $s $c
  nice -n 19 $PY miss58.py $s $c $D/out/sets/$s/V1w $TAGS >> $L 2>&1 || fail miss $s $c
}
for s in tune seen233 clean54; do
  TAGS=(${=ST[$s]})
  for c in $CANDS; do
    ( nice -n 19 $PY evalrun58.py $c 0 2 $s $TAGS > logs/set_${s}_${c}_0.log 2>&1 ) & p1=$!; PIDS=($p1)
    ( nice -n 19 $PY evalrun58.py $c 1 2 $s $TAGS > logs/set_${s}_${c}_1.log 2>&1 ) & p2=$!; PIDS+=($p2)
    wait $p1 || fail run $s $c; wait $p2 || fail run $s $c
    ls out/sets/$s/$c/*.fail >/dev/null 2>&1 && fail chunk $s $c
    echo "$s $c run done $(date)" >> $L; df -h / | tail -1 >> $L
    post $s $c; echo "$s $c post done $(date)" >> $L
  done
done
for c in $CANDS; do
  for sp in "clean54n t54a_l_s270 t54b_l_s271 t54c_l_s272" "clean54s t54d_l_s275" "clean54p t54e_l_s276"; do
    ts=(${=sp}); nm=$ts[1]; mkdir -p out/sets/$nm/$c
    for t in $ts[2,-1]; do for f in out/sets/clean54/$c/${t}_*.pkl; do ln -sf $D/$f out/sets/$nm/$c/${f:t}; done; done
    post $nm $c
  done
done
$PY cmp58.py T47 T53n V1w $CANDS > /dev/null 2>&1 || fail cmp
: > logs/video_check.txt
for v in draw/sets/*/*.mp4; do
  info=$(ffprobe -v error -select_streams v:0 -show_entries stream=codec_name,codec_tag_string,pix_fmt -of csv=p=0 $v 2>&1)
  err=$(ffmpeg -v error -i $v -f null - 2>&1 | wc -l | tr -d ' ')
  echo "$v $info decode_errors $err" >> logs/video_check.txt
done
kill $WD 2>/dev/null
echo "DONE $(date)" > logs/QB.DONE
