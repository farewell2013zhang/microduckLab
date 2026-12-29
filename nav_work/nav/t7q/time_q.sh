#!/bin/zsh
# t7q/time_q.sh SUF "ENV..." TAG F0 F1: the tracker on E-cores only (taskpolicy -c background), single-threaded cv2.
cd /Users/samsung-pc/MicroduckLab/nav_work/nav/t7q
PY=/Users/samsung-pc/MicroduckLab/.venvs/vision-sim/bin/python
env ${=2} OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 taskpolicy -c background $PY trk_q.py $3 $1 $4 $5 > logs/time$1.log 2>&1
$PY -c "
import json, numpy as np
K=[json.loads(l) for l in open('out/$3.trk_aligned_EQ$1.jsonl')]
a=np.array([k['rs_ms'] for k in K]); e=np.array([k['net_ms'] for k in K if k['net']]); h=np.array([k['rs_ms']-k['net_ms'] for k in K])
print('frames', len(K), 'per frame mean %.1f p50 %.1f p90 %.1f ms; epi (per epi frame) p50 %.1f; rest per frame mean %.1f p90 %.1f; per 2 frames mean %.1f' % (a.mean(), np.median(a), np.percentile(a,90), np.median(e), h.mean(), np.percentile(h,90), 2*a.mean()))
" >> logs/time$1.log
