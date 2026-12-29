#!/bin/zsh
# t12/rp12.sh "ORACLES" ["TAGS"]: design 055 T12a detection oracle, offline replay of the 12 TUNING recordings (t9/runs
# t9b/t9f1/t9f2/t9f12 x 37/39/42) with the current h2 config (FIX touch=0.03 + APP A2 llr:0.5:0.1:3:c, Python app_g as T11)
# and ORACLE=o (t12/trk_r12.py); score TRUTH=v with t12/score_h12.py. ONE process at a time (T12b runs in parallel).
cd /Users/samsung-pc/MicroduckLab/nav_work/nav/t12
PY=/Users/samsung-pc/MicroduckLab/.venvs/vision-sim/bin/python
E=(COAST_H=1 COAST_CONF=6 COAST_YOUNG=2 COAST_OFF=4 COAST_VDECAY=0.85 VPY_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 FAST_FIX=2 FAST_NET=1)
R=/Users/samsung-pc/MicroduckLab/nav_work/nav/t9/runs
TAGS=${2:-"$(for a in t9b t9f1 t9f2 t9f12; do for s in 37 39 42; do echo -n "${a}_l_s$s "; done; done)"}
for o in ${=1}; do for T in ${=TAGS}; do
  free=$(df -g / | tail -1 | awk '{print $4}'); [ "$free" -lt 5 ] && { echo "disk low ($free GB), stop"; exit 1; }
  if [ ! -f out/$T.score_rp_${o}_v_h.json ]; then
    env $E FIX=epi:mean:0.1:touch=0.03 APP=llr:0.5:0.1:3:c APP_IMPL=py ORACLE=$o $PY trk_r12.py $T $R rp_$o > logs/trk_${T}_$o.log 2>&1 && SRC_RUNS=$R TRUTH=v $PY score_h12.py $T rp_$o > logs/sc_${T}_$o.log 2>&1
    echo "$T $o done $(date +%T) rc=$?"
  fi
done; done
echo RP12 DONE
