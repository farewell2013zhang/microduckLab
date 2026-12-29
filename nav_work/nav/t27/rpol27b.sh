#!/bin/zsh
# t27/rpol27b.sh SEED: as rpol27.sh but aligned to the online sidecar: replay starts at the first frame the online sidecar processed
# (F0 = first non-skip row of runs/TAG.trk_live.jsonl; same net parity, same gap start); rows before F0 copied from the online rows
# (all acquire) so the scorer sees full length. Cache t27/olcache0; suffixes olb0 / olm0.
cd /Users/samsung-pc/MicroduckLab/nav_work/nav/t27
PY=/Users/samsung-pc/MicroduckLab/.venvs/vision-sim/bin/python
N=/Users/samsung-pc/MicroduckLab/nav_work/nav
E=(VPY_DIR=$N/t19/vpy_t19 COAST_H=1 COAST_CONF=6 COAST_YOUNG=2 COAST_OFF=4 COAST_VDECAY=0.85 VPY_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 TRUST=ev:4:1:3:30 ACQ=gap:2:22:4:2 SHOLD=mem:150:0:1:0.5 NETCACHE=$N/t27/olcache0 OUTD=$N/t27/ol/out FEAT=0 FIX=epi:mean:0.1:touch=0.03 APP=llr:0.5:0.1:3:c APP_IMPL=py)
T=t27b_l_s$1
F0=$($PY -c "import json; L=[json.loads(l) for l in open('runs/$T.trk_live.jsonl')]; print(next(i for i,r in enumerate(L) if not r.get('skip')))")
for A in olb0 olm0; do
  free=$(df -g /System/Volumes/Data | tail -1 | awk '{print $4}'); [ "$free" -lt 8 ] && { echo "disk low ($free GB), stop"; exit 1; }
  X=(); [ $A = olm0 ] && X=(MEARN=1 MFAIL=1 MUNK=1)
  [ -f ol/sc/out/$T.score_rp_${A}_v19_h.json ] && continue
  env $E $X F0=$F0 $PY trk_r27.py $T $N/t27/runs rp_$A > logs/ol_${T}_$A.log 2>&1 || { echo "$T $A trk fail"; exit 2; }
  O=ol/out/$T.trk_rp_$A.jsonl; { head -n $F0 runs/$T.trk_live.jsonl; cat $O; } > $O.tmp && mv $O.tmp $O
  TRUTH=v19 $PY score_ol27.py $T rp_$A > logs/olsc_${T}_$A.log 2>&1 || { echo "$T $A score fail"; exit 2; }
  echo "$T $A F0 $F0 done $(date +%T)"
done
exit 0
