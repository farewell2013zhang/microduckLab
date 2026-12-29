#!/bin/zsh
# t19/rp19b.sh SUF "ENV" ["TAGS"]: phase 2 offline replay of the 12 tuning recordings with trk_r19.py, vpy_t19 (EPI_REFL flag),
# NETCACHE / REALSTEP from ENV (default real step + cache_real), scored TRUTH=v19 (t19/truth/score_h19.py, TRK_DIR=t19/out).
cd /Users/samsung-pc/MicroduckLab/nav_work/nav/t19
PY=/Users/samsung-pc/MicroduckLab/.venvs/vision-sim/bin/python
E=(VPY_DIR=/Users/samsung-pc/MicroduckLab/nav_work/nav/t19/vpy_t19 COAST_H=1 COAST_CONF=6 COAST_YOUNG=2 COAST_OFF=4 COAST_VDECAY=0.85 VPY_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 REALSTEP=real NETCACHE=/Users/samsung-pc/MicroduckLab/nav_work/nav/t19/cache_real)
R=/Users/samsung-pc/MicroduckLab/nav_work/nav/t9/runs
S=$1; X=(${=2})
TAGS=${3:-"$(for a in t9b t9f1 t9f2 t9f12; do for s in 37 39 42; do echo -n "${a}_l_s$s "; done; done)"}
for T in ${=TAGS}; do
  free=$(df -g /System/Volumes/Data | tail -1 | awk '{print $4}'); [ "$free" -lt 8 ] && { echo "disk low ($free GB), stop"; exit 1; }
  if [ ! -f truth/out/$T.score_rp_${S}_v19_h.json ]; then
    env $E $X FEAT=${FEAT:-0} FIX=epi:mean:0.1:touch=0.03 APP=llr:0.5:0.1:3:c APP_IMPL=py $PY trk_r19b.py $T $R rp_$S > logs/trk_${T}_$S.log 2>&1 \
     && (cd truth && SRC_RUNS=$R TRK_DIR=/Users/samsung-pc/MicroduckLab/nav_work/nav/t19/out TRUTH=v19 $PY score_h19.py $T rp_$S > ../logs/sc19_${T}_$S.log 2>&1)
    echo "$T $S done $(date +%T) rc=$?"
  fi
done
echo RP19B $S DONE
