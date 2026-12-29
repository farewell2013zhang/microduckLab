#!/bin/zsh
# t42/chk42.sh: live sidecar REPLAY t9b_l_s37 (first 2500 frames): pre-T42 copy vs patched flag off (must be 0 row diffs) and flag on (smoke)
N=/Users/samsung-pc/MicroduckLab/nav_work/nav; cd $N/t34; PY=/Users/samsung-pc/MicroduckLab/.venvs/vision-sim/bin/python
E=(REPLAY=t9b_l_s37 R8=1 F1MAX=2500 FIX=epi:mean:0.1:touch=0.03 NET=Be7f COAST_H=1 COAST_CONF=6 COAST_YOUNG=2 COAST_OFF=4 COAST_VDECAY=0.85 FAST_FIX=2 FAST_NET=1 VPY_THREADS=2 REAL_AIM=point REAL_AIM_PULL=0.5 APP=llr:0.5:0.1:3:c TRUST=ev:4:1:3:30 ACQ=gap:2:22:4:2 SHOLD=mem:150:0:1:0.5 MEARN=1 MFAIL=1 MUNK=1 SHW=0 TRX=0 TRUST_IMPL=py VPY_DIR=$N/t13d/vpy_t13d OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1)
env $E $PY $N/t42/trk_live34_before.py $N/t42/chk/pre.jsonl > $N/t42/logs/chk_pre.log 2>&1
env $E $PY trk_live34.py $N/t42/chk/off.jsonl > $N/t42/logs/chk_off.log 2>&1
env $E FIXATE=45:15:4:1.5:0.0:3:6:turn $PY trk_live34.py $N/t42/chk/on.jsonl > $N/t42/logs/chk_on.log 2>&1
$PY - <<'P' > $N/t42/res/chk_off.txt
import json
N='/Users/samsung-pc/MicroduckLab/nav_work/nav/t42/chk/'
T={'rs_ms','app_ms','tr_ms','tof_ms','net_ms','recv_ms','start_ms','out_ms','state_age_ms','fx_ms','bs_ms','sm_ms','sf_ms'}
a=[json.loads(l) for l in open(N+'pre.jsonl')]; b=[json.loads(l) for l in open(N+'off.jsonl')]
nd=0
for x,y in zip(a,b):
    for k in set(x)|set(y):
        if k in T: continue
        if x.get(k)!=y.get(k): nd+=1
print('rows', len(a), len(b), 'diffs', nd, 'OK' if len(a)==len(b)==2500 and nd==0 else 'BAD')
c=[json.loads(l) for l in open(N+'on.jsonl')]
from collections import Counter
print('flag on st', Counter(r['st'] for r in c)); print('pre st', Counter(r['st'] for r in a))
P
echo "DONE $(date)" > $N/t42/logs/CHK.DONE
