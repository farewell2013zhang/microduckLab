#!/bin/zsh
# t19/rp19.sh = t18/rp17.sh with trk_r19.py (REALSTEP=, NETCACHE=, OUTD= passed from env), outputs in t19/out. Orig: t13d/rp13d.sh (copy of t13a/rp13.sh: trk_r17.py, score_h17.py, outputs in t13d) SUF "ENV" ["TAGS"]: T13a offline replay of the 12 TUNING recordings (t9/runs t9b/t9f1/t9f2/t9f12 x 37/39/42)
# with h2 (FIX touch=0.03 + APP A2 py) + extra env (TRUST=, SHOLD=), score TRUTH=v (t13a/score_h17.py). ONE process at a time.
cd /Users/samsung-pc/MicroduckLab/nav_work/nav/t19
PY=/Users/samsung-pc/MicroduckLab/.venvs/vision-sim/bin/python
E=(VPY_DIR=/Users/samsung-pc/MicroduckLab/nav_work/nav/t13a/vpy_t13a COAST_H=1 COAST_CONF=6 COAST_YOUNG=2 COAST_OFF=4 COAST_VDECAY=0.85 VPY_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1)
R=/Users/samsung-pc/MicroduckLab/nav_work/nav/t9/runs
S=$1; X=(${=2})
TAGS=${3:-"$(for a in t9b t9f1 t9f2 t9f12; do for s in 37 39 42; do echo -n "${a}_l_s$s "; done; done)"}
for T in ${=TAGS}; do
  free=$(df -g /System/Volumes/Data | tail -1 | awk '{print $4}'); [ "$free" -lt 8 ] && { echo "disk low ($free GB), stop"; exit 1; }
  if [ ! -f out/$T.score_rp_${S}_v_h.json ]; then
    env $E ${NETCACHE:+NETCACHE=$NETCACHE} ${REALSTEP:+REALSTEP=$REALSTEP} $X FEAT=${FEAT:-0} FIX=epi:mean:0.1:touch=0.03 APP=llr:0.5:0.1:3:c APP_IMPL=py $PY trk_r19.py $T $R rp_$S > logs/trk_${T}_$S.log 2>&1 && SRC_RUNS=$R TRUTH=v $PY score_h19.py $T rp_$S > logs/sc_${T}_$S.log 2>&1
    echo "$T $S done $(date +%T) rc=$?"
  fi
done
echo RP13 $S DONE
