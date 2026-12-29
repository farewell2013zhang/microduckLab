#!/bin/zsh
# t43b/q4.sh: waits for Q3, then tables (res/fin_*.md), OLD pictures, EMO_REL flag-off / flag-on replay check. Marker logs/Q4.DONE | Q4.FAIL
N=/Users/samsung-pc/MicroduckLab/nav_work/nav; PY=/Users/samsung-pc/MicroduckLab/.venvs/vision-sim/bin/python; LG=$N/t43b/logs; cd $N/t43b
while [ ! -f $LG/Q3.DONE ]; do [ -f $LG/Q3.FAIL ] && { touch $LG/Q4.FAIL; exit 1; }; sleep 60; done
$PY fin43b.py "twin OLD 12" res/old_fin.npz > res/fin_old.md 2>&1 || { touch $LG/Q4.FAIL; exit 1; }
for D in simrec simreal photo style t13c long; do $PY fin43b.py "sim $D" res/sim_${D}_fin.npz >> res/fin_sim.md 2>&1; done
$PY fin43b.py "sim 5 domains pooled" res/sim_simrec_fin.npz res/sim_simreal_fin.npz res/sim_photo_fin.npz res/sim_style_fin.npz res/sim_t13c_fin.npz >> res/fin_sim.md 2>&1
$PY fin43b.py "sim all 6" res/sim_*_fin.npz >> res/fin_sim.md 2>&1
$PY draw43b.py old res/old_fin.npz 0 "PK:0.5;MF:0.1;NMIN:4;ANYMF:0.35" 6 fin > $LG/draw_old.log 2>&1
# EMO_REL replay check on one recording: rows must equal out/*.trk_rp_lg.jsonl (EMO=log)
E=(VPY_DIR=$N/t19/vpy_t19 COAST_H=1 COAST_CONF=6 COAST_YOUNG=2 COAST_OFF=4 COAST_VDECAY=0.85 VPY_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 REALSTEP=real TRUST=ev:4:1:3:30 ACQ=gap:2:22:4:2 SHOLD=mem:150:0:1:0.5 MEARN=1 MFAIL=1 MUNK=1)
T=t9nf1_l_s42; O=$N/t43b/out_chk; mkdir -p $O; cd $N/t28
for R in 0 1; do
  env $E NETCACHE=$N/t39/cache OUTD=$O EMO=log EMO_REL=$R EMOLOG=$O/$T.emo_r$R.jsonl FEAT=0 FIX=epi:mean:0.1:touch=0.03 APP=llr:0.5:0.1:3:c APP_IMPL=py taskpolicy -b $PY trk_r28.py $T $N/t9/runs rp_r$R > $LG/chk_r$R.log 2>&1 || { touch $LG/Q4.FAIL; exit 1; }
  cmp $O/$T.trk_rp_r$R.jsonl $N/t43b/out/$T.trk_rp_lg.jsonl > $LG/cmp_r$R.txt 2>&1 && echo "R=$R rows identical" >> $LG/cmp_r$R.txt || echo "R=$R rows DIFFER" >> $LG/cmp_r$R.txt
done
touch $LG/Q4.DONE
