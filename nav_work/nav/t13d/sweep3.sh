#!/bin/zsh
# t13d sweep3: Rust checks with all ported T13d options on (SHW full + TRX BW/WS): Py vs Rs replay rows, PipeRs vs step path, full recordings
cd /Users/samsung-pc/MicroduckLab/nav_work/nav/t13d
PY=/Users/samsung-pc/MicroduckLab/.venvs/vision-sim/bin/python
A=(TRUST=ev:4:1:3:30 ACQ=gap:2:22:4:2 SHOLD=mem:150:0:1:0.5 SHW=w:0.15:0.006:0.6:0.2:4 TRX=x:2:2)
E=(VPY_DIR=$PWD/vpy_t13d COAST_H=1 COAST_CONF=6 COAST_YOUNG=2 COAST_OFF=4 COAST_VDECAY=0.85 VPY_THREADS=1 OMP_NUM_THREADS=1 FIX=epi:mean:0.1:touch=0.03 APP=llr:0.5:0.1:3:c APP_IMPL=rs $A)
for T in t9f1_l_s39 t9f12_l_s42; do
  for I in py rs; do env $E TRUST_IMPL=$I $PY trk_r13d.py $T ../t9/runs pr_$I > logs/pr_${T}_$I.log 2>&1; done
  $PY cmp13d.py $T pr_py pr_rs
  env $E $PY pipe_check13d.py $T 2>&1 | tail -3
done
echo SWEEP3 DONE
