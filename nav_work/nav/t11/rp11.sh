#!/bin/zsh
# t11/rp11.sh LANE NLANES "VARIANTS": design 055 T11 offline replay on the TUNING recordings only (seeds 37/39/42, the 12
# closed-loop recordings in t9/runs: t9b / t9f1 / t9f2 / t9f12). Variant f1 = h2 + F1 (FIX=epi:mean:0.1:touch=0.03, the
# adopted base); aTAU = f1 + APP=llr:TAU (Python app_g); rTAU = the same with the Rust AppModel (APP_IMPL=rs). Score TRUTH=v.
cd /Users/samsung-pc/MicroduckLab/nav_work/nav/t11
PY=/Users/samsung-pc/MicroduckLab/.venvs/vision-sim/bin/python
E=(COAST_H=1 COAST_CONF=6 COAST_YOUNG=2 COAST_OFF=4 COAST_VDECAY=0.85 VPY_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 FAST_FIX=2 FAST_NET=1)
R=/Users/samsung-pc/MicroduckLab/nav_work/nav/t9/runs
J=(); for v in ${=3}; do for a in t9b t9f1 t9f2 t9f12; do for s in 37 39 42; do J+=("${a}_l_s$s $v"); done; done; done
k=0
for j in "${J[@]}"; do
  if (( k % $2 == $1 )); then
    a=(${=j}); T=$a[1]; v=$a[2]
    A=0; I=py
    case $v in f1) ;; a*) A=llr:${v[2,-1]};; r*) A=llr:${v[2,-1]}; I=rs;; esac
    A=${A//_/:}
    if [ ! -f out/$T.score_rp_${v}_v_h.json ]; then
      env $E FIX=epi:mean:0.1:touch=0.03 APP=$A APP_IMPL=$I $PY trk_r11.py $T $R rp_$v > logs/trk_${T}_$v.log 2>&1 && SRC_RUNS=$R TRUTH=v $PY score_h11.py $T rp_$v > logs/sc_${T}_$v.log 2>&1
      echo "$T $v done $(date +%T)"
    fi
  fi
  k=$((k+1))
done
echo LANE $1 DONE
