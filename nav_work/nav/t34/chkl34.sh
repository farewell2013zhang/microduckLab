#!/bin/zsh
# t34/chkl34.sh NAME "ENV" [F1MAX] (= t29/chk29.sh with trk_live34.py): REPLAY of t9b_l_s37 (live env as t21 h2 c3 + R8 cache rounding) -> chk/NAME.jsonl
N=/Users/samsung-pc/MicroduckLab/nav_work/nav; cd $N/t34; PY=/Users/samsung-pc/MicroduckLab/.venvs/vision-sim/bin/python
E=(REPLAY=t9b_l_s37 R8=1 FIX=epi:mean:0.1:touch=0.03 NET=Be7f COAST_H=1 COAST_CONF=6 COAST_YOUNG=2 COAST_OFF=4 COAST_VDECAY=0.85 FAST_FIX=2 FAST_NET=1 VPY_THREADS=2 REAL_AIM=point REAL_AIM_PULL=0.5 APP=llr:0.5:0.1:3:c TRUST=ev:4:1:3:30 ACQ=gap:2:22:4:2 SHOLD=mem:150:0:1:0.5 SHW=0 TRX=0 TRUST_IMPL=py VPY_DIR=$N/t13d/vpy_t13d OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1)
[ -n "$3" ] && E+=(F1MAX=$3)
env $E ${=2} $PY trk_live34.py chk/$1.jsonl > logs/chk_$1.log 2>&1
echo "chk $1 rc=$?"
