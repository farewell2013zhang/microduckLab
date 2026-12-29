#!/bin/zsh
# t26b/chk25.sh NAME "ENV": 800-frame replay of t9b_l_s37 into t26b/chk (fresh cache), for the 0-diff checks.
N=/Users/samsung-pc/MicroduckLab/nav_work/nav; cd $N/t26b; PY=/Users/samsung-pc/MicroduckLab/.venvs/vision-sim/bin/python
E=(VPY_DIR=$N/t19/vpy_t19 COAST_H=1 COAST_CONF=6 COAST_YOUNG=2 COAST_OFF=4 COAST_VDECAY=0.85 VPY_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 REALSTEP=real TRUST=ev:4:1:3:30 ACQ=gap:2:22:4:2 SHOLD=mem:150:0:1:0.5)
T=${3:-t9b_l_s37}; mkdir -p chk/cache_$1 chk/out; rm -f chk/cache_$1/$T.*
env $E ${=2} F1MAX=${4:-800} OUTD=$N/t26b/chk/out NETCACHE=$N/t26b/chk/cache_$1 FEAT=0 FIX=epi:mean:0.1:touch=0.03 APP=llr:0.5:0.1:3:c APP_IMPL=py $PY trk_r26b.py $T $N/t9/runs rp_$1 > logs/chk_$1.log 2>&1
echo "chk $1 rc=$?"
