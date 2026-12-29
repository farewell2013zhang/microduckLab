#!/bin/zsh
# t53d/q53n.sh: T53n eval (tune, seen233) -> wait t54rec REC.DONE -> link recordings (new names) -> pose45/depth45 -> clean54 evalset. Markers logs/Q53N.A.DONE (part A), logs/Q53N.DONE | logs/Q53N.FAIL
setopt nonomatch
N=/Users/samsung-pc/MicroduckLab/nav_work/nav; cd $N/t53d; PY=/Users/samsung-pc/MicroduckLab/.venvs/vision-sim/bin/python
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MUJOCO_NUM_THREADS=1
rm -f logs/Q53N.DONE logs/Q53N.FAIL logs/Q53N.A.DONE; fail() { echo "FAIL $* $(date)" > logs/Q53N.FAIL; exit 1; }
df -h / | tail -1 > logs/q53n.log; date >> logs/q53n.log
for s in "tune t42v_l_s217 t42v_l_s218" "seen233 t42v_l_s233"; do
  set -- ${=s}; nm=$1; shift
  nice -n 19 $PY evalrun.py T53n 0 1 $nm $@ > logs/set_${nm}_T53n_0.log 2>&1 || fail run $nm
  ls out/sets/$nm/T53n/*.fail >/dev/null 2>&1 && fail chunk $nm
  nice -n 19 $PY postset.py $nm T53n $@ > logs/set_${nm}_T53n_post.log 2>&1 || fail post $nm
  CMPN=1 $PY cmpset.py $nm T53b T53n >> logs/q53n.log 2>&1 || fail cmp $nm
done
echo "A done $(date)" >> logs/q53n.log; echo "DONE $(date)" > logs/Q53N.A.DONE
R=$N/t54rec
while [ ! -f $R/logs/REC.DONE -a ! -f $R/REC.DONE -a ! -f $R/logs/REC.FAIL -a ! -f $R/REC.FAIL ]; do sleep 300; done
[ -f $R/logs/REC.FAIL -o -f $R/REC.FAIL ] && fail "t54rec REC.FAIL"
pgrep -f "release/vnav-twin" >/dev/null && fail "twin still running"
TAGS=(); for f in $R/seg/*.seg44.npz; do TAGS+=(${${f:t}%.seg44.npz}); done
echo "clean tags: $TAGS" >> logs/q53n.log
lnk() { [ -e $2 -o -L $2 ] || ln -s $1 $2; }
for t in $TAGS; do
  for f in $R/runs/${t}* $R/runs/*_${t}.* $R/runs/*_${t}_*; do [ -e $f ] && { lnk $f $N/t34/runs/${f:t}; lnk $f $N/t53/runs/${f:t}; }; done
  for f in $R/truth/*${t}*; do lnk $f $N/t34/truth/${f:t}; done
  lnk $R/seg/$t.seg44.npz $N/seg44/seg/$t.seg44.npz; lnk $R/seg/$t.seg44.npz $N/t53/seg/$t.seg44.npz
  s=${t##*_s}; [ -e $N/t34/mover_l_s$s.json ] || lnk $R/mover_l_s$s.json $N/t34/mover_l_s$s.json
  (cd $N/diag45; export HS=1
   for st in pose45 depth45; do [ -f out/$t.${st}.npz ] || nice -n 19 $PY $st.py $t >> logs/q54.log 2>logs/$st.$t.err || exit 1; done) || fail "diag45 $t"
done
df -h / | tail -1 >> logs/q53n.log
./evalset.sh clean54 2 "T47 T53 T53n T53b" $TAGS || fail evalset
echo "DONE $(date)" > logs/Q53N.DONE
