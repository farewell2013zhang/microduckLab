#!/bin/zsh
# t13a/pyrs13.sh: Py (trust13.py) vs Rust (vcore trust.rs via vpy_t13r TrustRs) on the c3 config, APP in Rust for both.
cd /Users/samsung-pc/MicroduckLab/nav_work/nav/t13a
PY=/Users/samsung-pc/MicroduckLab/.venvs/vision-sim/bin/python
E=(VPY_DIR=/Users/samsung-pc/MicroduckLab/nav_work/nav/t13a/vpy_t13r COAST_H=1 COAST_CONF=6 COAST_YOUNG=2 COAST_OFF=4 COAST_VDECAY=0.85 VPY_THREADS=1 OMP_NUM_THREADS=1 FIX=epi:mean:0.1:touch=0.03 APP=llr:0.5:0.1:3:c APP_IMPL=rs TRUST=ev:4:1:3:30 ACQ=gap:2:22:4:2 SHOLD=mem:150:0:1:0.5)
for T in ${=1}; do
  for I in py rs; do env $E TRUST_IMPL=$I $PY trk_r13.py $T ../t9/runs pr_$I > logs/pr_${T}_$I.log 2>&1; done
done
echo PYRS DONE
