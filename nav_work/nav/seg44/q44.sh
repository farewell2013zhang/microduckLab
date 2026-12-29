#!/bin/zsh
# seg44/q44.sh: align check (2 runs with full frames) -> render t34s/t42f (24 seeds) [+ t42g if t42b/logs/Q42B.DONE] -> rescore. Marker logs/Q44.DONE|FAIL
N=/Users/samsung-pc/MicroduckLab/nav_work/nav; cd $N/seg44; PY=/Users/samsung-pc/MicroduckLab/.venvs/vision-sim/bin/python
export OMP_NUM_THREADS=1 MUJOCO_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
rm -f logs/Q44.DONE logs/Q44.FAIL
S="214 216 217 218 219 220 222 224 226 227 228 229 230 232 233 234 236 237 238 239 240 241 242 246"
K=60 nice -n 19 $PY align44.py t42v_l_s217 t42v_l_s218 > res/align44_sum.txt 2>&1 || { echo align > logs/Q44.FAIL; exit 1; }
ARMS="t34s t42f"; [ -f $N/t42b/logs/Q42B.DONE ] && ARMS="$ARMS t42g"
for A in ${=ARMS}; do for s in ${=S}; do
  [ -f seg/${A}_l_s$s.seg44.npz ] && continue
  [ -f $N/t34/truth/${A}_l_s$s.truth19.npz ] || { echo "skip ${A}_l_s$s (no truth19)"; continue; }
  nice -n 19 $PY render44.py ${A}_l_s$s >> logs/render.log 2>&1 || { echo "render ${A}_l_s$s" > logs/Q44.FAIL; exit 1; }
done; done
nice -n 19 $PY rescore44.py ${=ARMS} > res/rescore44.txt 2>&1 || { echo rescore > logs/Q44.FAIL; exit 1; }
echo "DONE $(date) arms $ARMS" > logs/Q44.DONE
