#!/bin/zsh
# t10/rp10.sh LANE NLANES (copy of t9/rp9.sh, variant t03b only, outputs in t9/out): design 055 T9 offline replay batch (F1 threshold): every recording x variant, job k runs in lane k % NLANES.
# Variants: off (FIX=epi:mean:0.1, flag off = h2), t05 / t03 (touch=0.05 / 0.03), t05b (touch=0.05, border only). Score TRUTH=v.
cd /Users/samsung-pc/MicroduckLab/nav_work/nav/t9
PY=/Users/samsung-pc/MicroduckLab/.venvs/vision-sim/bin/python
E=(COAST_H=1 COAST_CONF=6 COAST_YOUNG=2 COAST_OFF=4 COAST_VDECAY=0.85 VPY_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 FAST_FIX=2 FAST_NET=1)
R8=/Users/samsung-pc/MicroduckLab/nav_work/nav/t8/runs; R7=/Users/samsung-pc/MicroduckLab/nav_work/nav/t7/runs
J=(); for v in t03b; do J+=("t7r_l_s8 $R7 $v" "t7r_l_s9 $R7 $v"); for a in t8r t8r0 t8rn; do for s in 38 40 41 43 44; do J+=("${a}_l_s$s $R8 $v"); done; done; done
k=0
for j in "${J[@]}"; do
  if (( k % $2 == $1 )); then
    a=(${=j}); T=$a[1]; R=$a[2]; v=$a[3]
    case $v in off) F=epi:mean:0.1;; t05) F=epi:mean:0.1:touch=0.05;; t03) F=epi:mean:0.1:touch=0.03;; t05b) F=epi:mean:0.1:touch=0.05b;; t03b) F=epi:mean:0.1:touch=0.03b;; esac
    if [ ! -f out/$T.score_rp_${v}_v_h.json ]; then
      env $E FIX=$F $PY trk_r9.py $T $R rp_$v > logs/trk_${T}_$v.log 2>&1 && SRC_RUNS=$R TRUTH=v $PY score_h9.py $T rp_$v > logs/sc_${T}_$v.log 2>&1
      echo "$T $v done $(date +%T)"
    fi
  fi
  k=$((k+1))
done
echo LANE $1 DONE
