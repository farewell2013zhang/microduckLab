#!/bin/zsh
# t13d/tm13d.sh TAG "FIXENV": E-core timing (taskpolicy -c background) of the Rust trust step, 3000 frames, c3 on the T13a build
# (vpy_t13r, t13a/trk_r13.py) vs c3 and c3+FIXENV on vpy_t13d (box-local mem dilation / appearance score); rows -> $TMPDIR.
cd /Users/samsung-pc/MicroduckLab/nav_work/nav/t13d
PY=/Users/samsung-pc/MicroduckLab/.venvs/vision-sim/bin/python
E=(COAST_H=1 COAST_CONF=6 COAST_YOUNG=2 COAST_OFF=4 COAST_VDECAY=0.85 VPY_THREADS=1 OMP_NUM_THREADS=1 F1MAX=3000 FIX=epi:mean:0.1:touch=0.03 APP=llr:0.5:0.1:3:c APP_IMPL=rs TRUST_IMPL=rs TRUST=ev:4:1:3:30 ACQ=gap:2:22:4:2 SHOLD=mem:150:0:1:0.5 OUTD=$TMPDIR)
T=$1
taskpolicy -c background env $E VPY_DIR=$PWD/../t13a/vpy_t13r $PY ../t13a/trk_r13.py $T ../t9/runs tm_old > /dev/null 2>&1
taskpolicy -c background env $E VPY_DIR=$PWD/vpy_t13d $PY trk_r13d.py $T ../t9/runs tm_c3 > /dev/null 2>&1
taskpolicy -c background env $E ${=2} VPY_DIR=$PWD/vpy_t13d $PY trk_r13d.py $T ../t9/runs tm_fix > /dev/null 2>&1
$PY - $T <<'P'
import sys, json, os, numpy as np
for s in ('tm_old', 'tm_c3', 'tm_fix'):
    R = [json.loads(l) for l in open(f"{os.environ['TMPDIR']}/{sys.argv[1]}.trk_{s}.jsonl")]
    t = np.array([r['T'].get('tr', 0) for r in R]); t2 = t[: len(t) // 2 * 2].reshape(-1, 2).sum(1)
    print(s, f'trust ms per 2 frames p50 {np.median(t2):.2f} p95 {np.percentile(t2,95):.2f} p99 {np.percentile(t2,99):.2f} max {t2.max():.1f}')
P
