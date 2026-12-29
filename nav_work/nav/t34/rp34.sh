#!/bin/zsh
# t34/rp34.sh SUF (= t31b/rp31b.sh with t34/trk_r34.py, scores t34/sc) "ENV" ["TAGS"]: offline replay of the 12 tuning recs with t30/trk_r34.py; base env = c3m3 (t27 rp27 env + MEARN/MFAIL/MUNK),
# NETCACHE = t19/cache_real read-only, scored TRUTH=v19 with t28/score_h28.py (outputs t28/sc).
cd /Users/samsung-pc/MicroduckLab/nav_work/nav/t34
PY=/Users/samsung-pc/MicroduckLab/.venvs/vision-sim/bin/python
N=/Users/samsung-pc/MicroduckLab/nav_work/nav
E=(VPY_DIR=$N/t19/vpy_t19 COAST_H=1 COAST_CONF=6 COAST_YOUNG=2 COAST_OFF=4 COAST_VDECAY=0.85 VPY_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 REALSTEP=real TRUST=ev:4:1:3:30 ACQ=gap:2:22:4:2 SHOLD=mem:150:0:1:0.5 NETCACHE=$N/t19/cache_real MEARN=1 MFAIL=1 MUNK=1)
R=$N/t9/runs
S=$1; X=(${=2})
TAGS=${3:-"$(for a in t9b t9f1 t9f2 t9f12; do for s in 37 39 42; do echo -n "${a}_l_s$s "; done; done)"}
for T in ${=TAGS}; do
  free=$(df -g /System/Volumes/Data | tail -1 | awk '{print $4}'); [ "$free" -lt 8 ] && { echo "disk low ($free GB), stop"; exit 1; }
  if [ ! -f sc/out/$T.score_rp_${S}_v19_h.json ]; then
    env $E $X FEAT=0 FIX=epi:mean:0.1:touch=0.03 APP=llr:0.5:0.1:3:c APP_IMPL=py $PY trk_r34.py $T $R rp_$S > logs/trk_${T}_$S.log 2>&1 \
     && (cd $N/t19/truth && SRC_RUNS=$R TRK_DIR=$N/t34/out TRUTH=v19 $PY $N/t34/score_h34.py $T rp_$S > $N/t34/logs/sc_${T}_$S.log 2>&1)
    rc=$?; echo "$T $S done $(date +%T) rc=$rc"; [ $rc -ne 0 ] && exit 2
  fi
done
echo RP34 $S DONE
