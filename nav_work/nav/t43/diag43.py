"""t43/diag43.py: which lag / how strong the 'move' verdicts are on on vs W frames (turn < 30 and all), new 12."""
import sys, json, numpy as np
sys.argv = ['x']; sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/t43'); import ana43 as A
from collections import Counter
C = {k: Counter() for k in ('on<30', 'W<30', 'on>=60', 'W>=60')}; Q = {k: [] for k in C}
for t in A.tags('new'):
    S = A.load(t); E = {}
    for l in open(f'{A.N}/t43/out/{t}.emo_log.jsonl'):
        r = json.loads(l); E[r['i']] = r
    for i in np.nonzero(S['trk'] & (S['V'] == 1))[0]:
        b = '<30' if S['rate'][i] < 30 else ('>=60' if S['rate'][i] >= 60 else None)
        if b is None: continue
        k = ('on' if S['on'][i] else 'W') + b; lags = E[int(i)]['ev']['lags']
        fire = [j for j, x in enumerate(lags) if x is not None and x[5] >= 2 and x[0] / max(x[0] + x[1], 1e-6) >= 0.3]
        C[k]['first_lag%d' % fire[0]] += 1; C[k]['nfire%d' % len(fire)] += 1
        x = lags[fire[0]]; Q[k].append((x[5], x[0] / max(x[0] + x[1], 1e-6), x[9], x[10]))
for k in C:
    q = np.array(Q[k]); print(k, len(q), dict(sorted(C[k].items())), 'median nm %.0f share %.2f tm %.2f nbg %.0f' % tuple(np.median(q, 0)))
