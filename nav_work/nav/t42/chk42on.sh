#!/bin/zsh
# t42/chk42.sh: live sidecar REPLAY t9b_l_s37 (first 2500 frames): pre-T42 copy vs patched flag off (must be 0 row diffs) and flag on (smoke)
N=/Users/samsung-pc/MicroduckLab/nav_work/nav; cd $N/t34; PY=/Users/samsung-pc/MicroduckLab/.venvs/vision-sim/bin/python
E=(R8=1 F1MAX=${F1:-2500} REPLAY=${RP:-t9b_l_s37} FIX=epi:mean:0.1:touch=0.03 NET=Be7f COAST_H=1 COAST_CONF=6 COAST_YOUNG=2 COAST_OFF=4 COAST_VDECAY=0.85 FAST_FIX=2 FAST_NET=1 VPY_THREADS=2 REAL_AIM=point REAL_AIM_PULL=0.5 APP=llr:0.5:0.1:3:c TRUST=ev:4:1:3:30 ACQ=gap:2:22:4:2 SHOLD=mem:150:0:1:0.5 MEARN=1 MFAIL=1 MUNK=1 SHW=0 TRX=0 TRUST_IMPL=py VPY_DIR=$N/t13d/vpy_t13d OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1)
env $E FIXATE=${FXS:-45:15:4:1.5:-0.25:3:6:all} $PY trk_live34.py $N/t42/chk/${OUTN:-onall}.jsonl > $N/t42/logs/chk_${OUTN:-onall}.log 2>&1
echo rc $?
