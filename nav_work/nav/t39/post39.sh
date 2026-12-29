#!/bin/zsh
# t39/post39.sh TAG...: design 055 T39 offline chain for a new t39/runs recording: links into t9/runs (new tag names only, nothing
# overwritten), t9/post_9.sh, truth19 (geom19 uses the T39 mover log yaw), t38 close-range fix (mk38 + unk38), realistic camera
# step (fk_real19 x2 + realstep19), net cache t39/cache (built on the first replay), c3m3 replay (t28/rp28.sh c3c) + v38 rescore.
N=/Users/samsung-pc/MicroduckLab/nav_work/nav; PY=/Users/samsung-pc/MicroduckLab/.venvs/vision-sim/bin/python
MPY=/Users/samsung-pc/MicroduckLab/repos/microduck_rl/.venv/bin/python
cd $N
for T in "$@"; do
  for f in $N/t39/runs/*${T}[._]*(N); do b=${f:t}; [ -e $N/t9/runs/$b ] || ln -s $f $N/t9/runs/$b; done
  (cd t9 && ./post_9.sh $T) || { echo "post_9 $T failed"; exit 1; }
  (cd t19/truth && $PY truth19.py $T > $N/t39/logs/truth19_$T.log 2>&1) || { echo "truth19 $T failed"; exit 1; }
  $PY t38/mk38.py $T > t39/logs/mk38_$T.log 2>&1 && $PY t38/unk38.py > t39/logs/unk38_$T.log 2>&1 || { echo "t38 $T failed"; exit 1; }
  (RS_INTERP=cubic RS_D0_MS=0 RS_J_MS=0 RS_SUF=_c0 $MPY t19/fk_real19.py $T $N/t9/runs && RS_INTERP=cubic RS_SUF=_c $MPY t19/fk_real19.py $T $N/t9/runs \
    && $PY t19/realstep19.py $T) > t39/logs/rs_$T.log 2>&1 || { echo "realstep $T failed"; exit 1; }
  (cd t28 && ./rp28.sh c3c "NETCACHE=$N/t39/cache" "$T") || { echo "replay $T failed"; exit 1; }
  $PY t39/rescore39.py t28/sc c3c $T >> t39/logs/rescore.log 2>&1 || { echo "rescore $T failed"; exit 1; }
  echo "post39 $T done $(date +%T)"
done
