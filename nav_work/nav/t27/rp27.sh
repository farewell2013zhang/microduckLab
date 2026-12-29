#!/bin/zsh
# t27/rp27.sh SUF "ENV" ["TAGS"]: offline replay of the 12 tuning recs with t27/trk_r27.py (vpy_t19, REALSTEP=real, h2 = F1 + A2 + c3,
# NETCACHE = t19/cache_real read-only = c3r's), scored TRUTH=v19 with t27/score_h27.py (t19 truth, outputs t27/sc). Same env as t26b/rp26b.sh.
cd /Users/samsung-pc/MicroduckLab/nav_work/nav/t27
PY=/Users/samsung-pc/MicroduckLab/.venvs/vision-sim/bin/python
N=/Users/samsung-pc/MicroduckLab/nav_work/nav
E=(VPY_DIR=$N/t19/vpy_t19 COAST_H=1 COAST_CONF=6 COAST_YOUNG=2 COAST_OFF=4 COAST_VDECAY=0.85 VPY_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 REALSTEP=real TRUST=ev:4:1:3:30 ACQ=gap:2:22:4:2 SHOLD=mem:150:0:1:0.5 NETCACHE=$N/t19/cache_real)
R=$N/t9/runs
S=$1; X=(${=2})
TAGS=${3:-"$(for a in t9b t9f1 t9f2 t9f12; do for s in 37 39 42; do echo -n "${a}_l_s$s "; done; done)"}
for T in ${=TAGS}; do
  free=$(df -g /System/Volumes/Data | tail -1 | awk '{print $4}'); [ "$free" -lt 8 ] && { echo "disk low ($free GB), stop"; exit 1; }
  if [ ! -f sc/out/$T.score_rp_${S}_v19_h.json ]; then
    env $E $X FEAT=0 FIX=epi:mean:0.1:touch=0.03 APP=llr:0.5:0.1:3:c APP_IMPL=py $PY trk_r27.py $T $R rp_$S > logs/trk_${T}_$S.log 2>&1 \
     && (cd $N/t19/truth && SRC_RUNS=$R TRK_DIR=$N/t27/out TRUTH=v19 $PY $N/t27/score_h27.py $T rp_$S > $N/t27/logs/sc_${T}_$S.log 2>&1)
    rc=$?; echo "$T $S done $(date +%T) rc=$rc"; [ $rc -ne 0 ] && exit 2
  fi
done
echo RP27 $S DONE
