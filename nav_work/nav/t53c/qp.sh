#!/bin/zsh
# t53c/qp.sh TAGR: probe round (2 workers) on the must-pass windows; marker logs/QP_TAGR.DONE|FAIL. extra args = KEY=VAL overrides
cd /Users/samsung-pc/MicroduckLab/nav_work/nav/t53c; PY=/Users/samsung-pc/MicroduckLab/.venvs/vision-sim/bin/python; R=$1; shift
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
rm -f logs/QP_$R.DONE logs/QP_$R.FAIL; df -h / | tail -1 > logs/qp_$R.out
run() { nice -n 19 $PY probe53.py ${R}_$1 $2 $3 $4 "$@[5,-1]" > logs/${R}_$1.out 2>&1 || echo "FAIL $1" >> logs/qp_$R.out; }
( run rug t42v_l_s233 2280 2390 $@; run b218 t42v_l_s218 5255 5320 $@; run b233 t42v_l_s233 6185 6230 $@; run c1 t42v_l_s218 2612 2678 $@ ) &
( run c2 t42v_l_s218 7278 7353 $@; run w233 t42v_l_s233 6540 6600 $@; run b217 t42v_l_s217 7440 7500 $@; run w217 t42v_l_s217 8826 8880 $@ ) &
wait
for x in rug:t42v_l_s233:2280:2380 b218:t42v_l_s218:5283:5299 b233:t42v_l_s233:6204:6214 c2:t42v_l_s218:7278:7353 w233:t42v_l_s233:6570:6590 b217:t42v_l_s217:7475:7487 spin:t42v_l_s233:2357:2360 exit:t42v_l_s233:2361:2368 c1:t42v_l_s218:2612:2678 w217:t42v_l_s217:8826:8880; do
  n=${x%%:*}; rest=${x#*:}; src=${R}_$n; [ $n = spin -o $n = exit ] && src=${R}_rug
  $PY prb53.py $src ${=rest//:/ } draw >> logs/qp_$R.out 2>&1
done
grep -h SUMMARY logs/${R}_*.out >> logs/qp_$R.out
echo "DONE $(date)" > logs/QP_$R.DONE
