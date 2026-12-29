#!/bin/zsh
# t42b/chk42b.sh: live sidecar REPLAY t9b_l_s37 (2500 frames): t42b/trk_live34_before.py vs patched t34/trk_live34.py, flag off and
# FIXATE on (T42 mode, no BAN42B) must both give 0 row diffs; BAN42B on = smoke. Results t42b/res/chk_off.txt. Marker logs/CHK.DONE
N=/Users/samsung-pc/MicroduckLab/nav_work/nav; cd $N/t34; PY=/Users/samsung-pc/MicroduckLab/.venvs/vision-sim/bin/python; O=$N/t42b/chk
E=(REPLAY=t9b_l_s37 R8=1 F1MAX=2500 FIX=epi:mean:0.1:touch=0.03 NET=Be7f COAST_H=1 COAST_CONF=6 COAST_YOUNG=2 COAST_OFF=4 COAST_VDECAY=0.85 FAST_FIX=2 FAST_NET=1 VPY_THREADS=2 REAL_AIM=point REAL_AIM_PULL=0.5 APP=llr:0.5:0.1:3:c TRUST=ev:4:1:3:30 ACQ=gap:2:22:4:2 SHOLD=mem:150:0:1:0.5 MEARN=1 MFAIL=1 MUNK=1 SHW=0 TRX=0 TRUST_IMPL=py VPY_DIR=$N/t13d/vpy_t13d OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1)
FS=45:20:4:1.6:0.25:3:6:all:0.05
rm -f $N/t42b/logs/CHK.DONE $O/*.jsonl*
env $E $PY $N/t42b/trk_live34_before.py $O/pre.jsonl > $N/t42b/logs/chk_pre.log 2>&1
env $E $PY trk_live34.py $O/off.jsonl > $N/t42b/logs/chk_off.log 2>&1
env $E FIXATE=$FS $PY $N/t42b/trk_live34_before.py $O/fxpre.jsonl > $N/t42b/logs/chk_fxpre.log 2>&1
env $E FIXATE=$FS $PY trk_live34.py $O/fxon.jsonl > $N/t42b/logs/chk_fxon.log 2>&1
env $E FIXATE=$FS BAN42B=${BB:-3:0.2:20:0.3:12} $PY trk_live34.py $O/bon.jsonl > $N/t42b/logs/chk_bon.log 2>&1
$PY - <<'P' > $N/t42b/res/chk_off.txt
import json
from collections import Counter
N='/Users/samsung-pc/MicroduckLab/nav_work/nav/t42b/chk/'
T={'rs_ms','app_ms','tr_ms','tof_ms','net_ms','recv_ms','start_ms','out_ms','state_age_ms','fx_ms','bs_ms','sm_ms','sf_ms','em_ms'}
def cmp(p, q, name):
    a=[json.loads(l) for l in open(N+p)]; b=[json.loads(l) for l in open(N+q)]
    nd=sum(1 for x,y in zip(a,b) for k in set(x)|set(y) if k not in T and x.get(k)!=y.get(k))
    print(name, 'rows', len(a), len(b), 'diffs', nd, 'OK' if len(a)==len(b)==2500 and nd==0 else 'BAD')
cmp('pre.jsonl','off.jsonl','flag off')
cmp('fxpre.jsonl','fxon.jsonl','FIXATE only (T42 mode)')
c=[json.loads(l) for l in open(N+'bon.jsonl')]
print('BAN42B on st', Counter(r['st'] for r in c)); print('FIXATE only st', Counter(json.loads(l)['st'] for l in open(N+'fxon.jsonl')))
S=json.load(open(N+'bon.jsonl.fx42.json')); print('BAN42B n', S['n'], 'bz_ms', S['bz_ms'])
P
echo "DONE $(date)" > $N/t42b/logs/CHK.DONE
