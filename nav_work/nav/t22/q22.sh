#!/bin/zsh
# t22/q22.sh: phase 1-3 queue. e3 = h2 c3 with NET=Et13e3 (new cache t22/cache_e3, real step); b7chk = Be7f through trk_r22 on the
# T19 cache (must equal c3r); then scoring tables, net-level stats, error breakdown, wrong-frame drawings, E-core timing. Ends with Q22 DONE / Q22 FAIL.
cd /Users/samsung-pc/MicroduckLab/nav_work/nav/t22
PY=/Users/samsung-pc/MicroduckLab/.venvs/vision-sim/bin/python; N=/Users/samsung-pc/MicroduckLab/nav_work/nav
df -h /System/Volumes/Data | tail -1
EN="NET=Et13e3 NETCACHE=$N/t22/cache_e3"
./rp22.sh e3 "$EN" "t9b_l_s37 t9b_l_s42 t9f1_l_s39 t9f2_l_s37 t9f2_l_s42 t9f12_l_s39" > logs/laneA.out 2>&1 &
pa=$!
./rp22.sh e3 "$EN" "t9b_l_s39 t9f1_l_s37 t9f1_l_s42 t9f2_l_s39 t9f12_l_s37 t9f12_l_s42" > logs/laneB.out 2>&1 &
pb=$!
wait $pa; ra=$?; wait $pb; rb=$?
[ $ra -ne 0 -o $rb -ne 0 ] && { echo "Q22 FAIL replay lanes $ra $rb"; exit 1; }
./rp22.sh b7chk "NET=Be7f NETCACHE=$N/t19/cache_real" "t9b_l_s37 t9f12_l_s42" > logs/b7chk.out 2>&1 || { echo "Q22 FAIL b7chk"; exit 1; }
for t in t9b_l_s37 t9f12_l_s42; do $PY -c "
import json
a=[json.loads(l) for l in open('$N/t19/out/$t.trk_rp_c3r.jsonl')]; b=[json.loads(l) for l in open('out/$t.trk_rp_b7chk.jsonl')]
K=('st','u','v','half','id','path','tr','bb')
print('$t b7chk vs c3r rows',len(a),len(b),'diffs',sum(1 for x,y in zip(a,b) if any(x.get(k)!=y.get(k) for k in K)))"; done > res/b7chk.txt 2>&1
$PY sum22.py c3r e3 > res/table22.txt 2>&1 && $PY fin22.py c3r e3 > res/fin22.txt 2>&1 || { echo "Q22 FAIL tables"; exit 1; }
$PY net22.py Et13e3 $N/t22/cache_e3 > res/net_Et13e3.txt 2>&1 && $PY netsum22.py Be7f Et13e3 > res/netsum22.txt 2>&1 || { echo "Q22 FAIL net"; exit 1; }
$PY err22.py c3r Be7f e3 Et13e3 > res/err22.txt 2>&1 || { echo "Q22 FAIL err"; exit 1; }
$PY why22.py off c3r e3 > res/why22.txt 2>&1 && $PY draw22w.py off c3r 2 > logs/draw_c3r.out 2>&1 && $PY draw22w.py off e3 2 > logs/draw_e3.out 2>&1 || echo "draw problem (continuing)"
# E-core timing: same recording, first 1200 frames, net cache miss (net + epi run), ABAB order, rows to t22/tm
mkdir -p tm; E=(VPY_DIR=$N/t19/vpy_t19 COAST_H=1 COAST_CONF=6 COAST_YOUNG=2 COAST_OFF=4 COAST_VDECAY=0.85 VPY_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 REALSTEP=real TRUST=ev:4:1:3:30 ACQ=gap:2:22:4:2 SHOLD=mem:150:0:1:0.5 FIX=epi:mean:0.1:touch=0.03 APP=llr:0.5:0.1:3:c APP_IMPL=py F1MAX=1200 OUTD=$N/t22/tm)
for k in 1 2; do for NET in Be7f Et13e3; do rm -rf tm/c_$NET; mkdir -p tm/c_$NET
  taskpolicy -c background env $E NET=$NET NETCACHE=$N/t22/tm/c_$NET $PY trk_r22.py t9b_l_s39 $N/t9/runs tm_${NET}_$k > logs/tm_${NET}_$k.log 2>&1 || echo "tm fail $NET $k"
done; done
$PY - > res/time22.txt 2>&1 <<'P'
import json, numpy as np
for net in ('Be7f', 'Et13e3'):
    t = []
    for k in (1, 2):
        t += [r['T']['net'] for r in map(json.loads, open(f'tm/t9b_l_s39.trk_tm_{net}_{k}.jsonl')) if 'net' in r.get('T', {})]
    t = np.array(t); print(f'{net:7s} E-core (taskpolicy background, 1 thread) net+epi ms per net frame (= per 2 frames): n {len(t)} mean {t.mean():.1f} p50 {np.median(t):.1f} p95 {np.percentile(t,95):.1f}')
P
rm -rf tm/c_*
df -h /System/Volumes/Data | tail -1
echo Q22 DONE
