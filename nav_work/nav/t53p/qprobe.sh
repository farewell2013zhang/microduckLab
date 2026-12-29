#!/bin/zsh
# t53p/qprobe.sh R [KEY=VAL ...]: T53p probe round R (2 workers) on the must-pass + tune-spill windows; then scoring (+ T53n eval-chunk reference). Marker logs/QP_R.DONE|FAIL
cd /Users/samsung-pc/MicroduckLab/nav_work/nav/t53p; PY=/Users/samsung-pc/MicroduckLab/.venvs/vision-sim/bin/python; R=$1; shift
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
rm -f logs/QP_$R.DONE logs/QP_$R.FAIL; df -h / | tail -1 > logs/qp_$R.out
trap '[ -f logs/QP_$R.DONE ] || echo "FAIL trap $(date)" > logs/QP_$R.FAIL' EXIT
run() { nice -n 19 $PY probe53p.py ${R}_$1 $2 $3 $4 "$@[5,-1]" > logs/${R}_$1.out 2>&1 || echo "FAIL $1" >> logs/qp_$R.out; }
( run c1 t42v_l_s218 2612 2678 $@; run rug t42v_l_s233 2280 2390 $@; run w217 t42v_l_s217 8826 8880 $@; run b217 t42v_l_s217 7440 7500 $@ ) &
( run c2 t42v_l_s218 7278 7353 $@; run l233 t42v_l_s233 9600 9660 $@; run sp1 t42v_l_s217 140 170 $@; run sp2 t42v_l_s217 3925 3965 $@; run b218 t42v_l_s218 5255 5320 $@ ) &
wait
for x in c1:t42v_l_s218:2612:2678 c2:t42v_l_s218:7278:7353 w217:t42v_l_s217:8826:8880 rug:t42v_l_s233:2280:2390 spin:t42v_l_s233:2357:2360 exit:t42v_l_s233:2361:2368 l233:t42v_l_s233:9625:9645 sp1:t42v_l_s217:140:170 sp2:t42v_l_s217:3925:3965 b217:t42v_l_s217:7440:7500 b218:t42v_l_s218:5255:5320; do
  n=${x%%:*}; rest=${x#*:}; src=${R}_$n; [ $n = spin -o $n = exit ] && src=${R}_rug
  $PY prb53.py $src ${=rest//:/ } draw >> logs/qp_$R.out 2>&1
done
grep -q FAIL logs/qp_$R.out && exit 1
echo "DONE $(date)" > logs/QP_$R.DONE
