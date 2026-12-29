#!/bin/zsh
# t23/time23.sh NET: E-core timing (taskpolicy background, 1 thread), t9b_l_s39 first 1200 frames, cache miss (net + epi + prior warp), ABAB vs Be7f.
cd /Users/samsung-pc/MicroduckLab/nav_work/nav/t23
PY=/Users/samsung-pc/MicroduckLab/.venvs/vision-sim/bin/python; N=/Users/samsung-pc/MicroduckLab/nav_work/nav
mkdir -p tm; E=(VPY_DIR=$N/t19/vpy_t19 COAST_H=1 COAST_CONF=6 COAST_YOUNG=2 COAST_OFF=4 COAST_VDECAY=0.85 VPY_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 REALSTEP=real TRUST=ev:4:1:3:30 ACQ=gap:2:22:4:2 SHOLD=mem:150:0:1:0.5 FIX=epi:mean:0.1:touch=0.03 APP=llr:0.5:0.1:3:c APP_IMPL=py F1MAX=1200 OUTD=$N/t23/tm)
for k in 1 2; do for NET in Be7f $1; do rm -rf tm/c_$NET; mkdir -p tm/c_$NET
  taskpolicy -c background env $E NET=$NET NETCACHE=$N/t23/tm/c_$NET $PY trk_r23.py t9b_l_s39 $N/t9/runs tm_${NET}_$k > logs/tm_${NET}_$k.log 2>&1 || echo "tm fail $NET $k"
done; done
$PY - $1 > res/time23.txt 2>&1 <<'P'
import json, sys, numpy as np
for net in ('Be7f', sys.argv[1]):
    for k in (1, 2):
        t = np.array([r['T']['net'] for r in map(json.loads, open(f'tm/t9b_l_s39.trk_tm_{net}_{k}.jsonl')) if 'net' in r.get('T', {})])
        print(f'{net:7s} run {k} E-core (taskpolicy background, 1 thread) net+epi+prior ms per net frame: n {len(t)} mean {t.mean():.1f} p50 {np.median(t):.1f} p95 {np.percentile(t,95):.1f}')
P
rm -rf tm/c_*; cat res/time23.txt
