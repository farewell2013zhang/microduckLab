#!/bin/zsh
# t17/chk16.sh SUF "ENV" REC: one offline replay (trk_r17 only) + row diff vs t14 c3 rows
cd /Users/samsung-pc/MicroduckLab/nav_work/nav/t17
PY=/Users/samsung-pc/MicroduckLab/.venvs/vision-sim/bin/python
E=(VPY_DIR=/Users/samsung-pc/MicroduckLab/nav_work/nav/t13a/vpy_t13a COAST_H=1 COAST_CONF=6 COAST_YOUNG=2 COAST_OFF=4 COAST_VDECAY=0.85 VPY_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1)
env $E ${=2} FIX=epi:mean:0.1:touch=0.03 APP=llr:0.5:0.1:3:c APP_IMPL=py $PY trk_r17.py $3 /Users/samsung-pc/MicroduckLab/nav_work/nav/t9/runs rp_$1 > logs/trk_$3_$1.log 2>&1
$PY - $3 $1 <<'P'
import sys, json
a = [json.loads(l) for l in open(f'/Users/samsung-pc/MicroduckLab/nav_work/nav/t14/out/{sys.argv[1]}.trk_rp_c3.jsonl')]
b = [json.loads(l) for l in open(f'/Users/samsung-pc/MicroduckLab/nav_work/nav/t17/out/{sys.argv[1]}.trk_rp_{sys.argv[2]}.jsonl')]
ks = lambda r: {k: v for k, v in r.items() if not k.endswith('_ms') and k not in ('tr_ms', 'ms', 'dt', 'T')}
d = sum(1 for x, y in zip(a, b) if ks(x) != ks(y))
print('rows', len(a), len(b), 'diffs', d)
P
