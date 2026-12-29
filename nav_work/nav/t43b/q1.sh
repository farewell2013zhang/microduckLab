#!/bin/zsh
# t43b/q1.sh: lock-mask dumps for the T43b offline evaluation. EMO=log + EMOMASK replays (rows must equal the c3c / c3m3 rows):
# twin NEW 12 + OLD 12 (t28/trk_r28.py, c3c env as t43/rp43.sh), vision-sim held-out S (t31/trk_s31.py 5 domains, t34/trk_s34.py long).
# Out t43b/out: TAG.trk_rp_lg.jsonl, TAG.emo_lg.jsonl, TAG.emask_lg.npz (sim: SEQ_S.trk_lg43b.jsonl + .emask/.emo). Marker logs/Q1.DONE | Q1.FAIL
N=/Users/samsung-pc/MicroduckLab/nav_work/nav; PY=/Users/samsung-pc/MicroduckLab/.venvs/vision-sim/bin/python; O=$N/t43b/out; LG=$N/t43b/logs
fail() { echo "Q1 FAIL $* $(date)"; touch $LG/Q1.FAIL; exit 1; }
diskok() { free=$(df -g /System/Volumes/Data | tail -1 | awk '{print $4}'); [ "$free" -lt 8 ] && fail "disk low ($free GB)"; }
E=(VPY_DIR=$N/t19/vpy_t19 COAST_H=1 COAST_CONF=6 COAST_YOUNG=2 COAST_OFF=4 COAST_VDECAY=0.85 VPY_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 REALSTEP=real TRUST=ev:4:1:3:30 ACQ=gap:2:22:4:2 SHOLD=mem:150:0:1:0.5 MEARN=1 MFAIL=1 MUNK=1)
NEW="$(for a in b f1 f2 f12; do for s in 37 39 42; do echo -n "t9n${a}_l_s$s "; done; done)"; OLD="${NEW//t9n/t9}"
echo "Q1 start $(date)"
cd $N/t28
for T in ${=NEW} ${=OLD}; do
  diskok; [ -f $O/$T.emask_lg.npz ] && continue
  case $T in t9n*) NC=$N/t39/cache;; *) NC=$N/t19/cache_real;; esac
  env $E NETCACHE=$NC OUTD=$O EMO=log EMOLOG=$O/$T.emo_lg.jsonl EMOMASK=$O/$T.emask_lg.npz FEAT=0 FIX=epi:mean:0.1:touch=0.03 APP=llr:0.5:0.1:3:c APP_IMPL=py taskpolicy -b $PY trk_r28.py $T $N/t9/runs rp_lg > $LG/trk_$T.log 2>&1 || fail trk $T
  echo "$T done $(date +%T)"
done
source $N/t31/arm_env.sh
X=(MEARN=1 MFAIL=1 MUNK=1 EMO=log SIMSTEP=S OUTD=$O)
cd $N/t31
for D in simrec simreal photo style t13c; do
  for Q in $($PY -c "import sys; sys.path.insert(0,'.'); import sim31; print(' '.join(sim31.seqs('$D')))"); do
    diskok; T=${Q//\//__}_S; [ -f $O/$T.emask_lg.npz ] && continue
    env $E $X EMOLOG=$O/$T.emo_lg.jsonl EMOMASK=$O/$T.emask_lg.npz taskpolicy -b $PY trk_s31.py $Q lg43b > $LG/trk_$T.log 2>&1 || fail $Q
  done; echo "sim $D done $(date +%T)"
done
cd $N/t34; export T31_TEX=$N/t34/tex
for Q in $($PY -c "import sys; sys.path.insert(0,'$N/t31'); import sim31; sys.path.insert(0,'$N/t34'); import sim34; print(' '.join(sim31.seqs('long')))"); do
  diskok; T=${Q//\//__}_S; [ -f $O/$T.emask_lg.npz ] && continue
  env $E $X EMOLOG=$O/$T.emo_lg.jsonl EMOMASK=$O/$T.emask_lg.npz taskpolicy -b $PY trk_s34.py $Q lg43b > $LG/trk_$T.log 2>&1 || fail $Q
done
echo "sim long done $(date +%T)"
touch $LG/Q1.DONE; echo "Q1 DONE $(date)"
