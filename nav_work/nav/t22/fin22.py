"""t22/fin22.py BASE ARM: per-recording vw / kept / AW-per-tracked for BASE and ARM (12 tuning recs, TRUTH=v19), paired diff ARM-BASE,
better n/12 and recording-bootstrap 95% CI (4000 resamples, seed 0)."""
import sys, numpy as np
N = '/Users/samsung-pc/MicroduckLab/nav_work/nav'; sys.path.insert(0, f'{N}/t22'); sys.path.insert(0, f'{N}/t18')
import m17
from sum22 import load
b, a = sys.argv[1], sys.argv[2]; B, A = load(b), load(a); rng = np.random.default_rng(0)
print(m17.line(b, B)); print(m17.line(a, A))
P = {k: (m17.per(B, k), m17.per(A, k)) for k in ('vw', 'kept', 'aw')}
print(f"{'rec':12s} " + '  '.join(f'{k}:{b}/{a}' for k in ('vw', 'kept', 'aw/trk')))
for t in B:
    print(f"{t:12s} " + '  '.join(f'{P[k][0][t]:5.1f}/{P[k][1][t]:5.1f}' for k in ('vw', 'kept', 'aw')))
for k in ('vw', 'kept', 'aw'):
    d = np.array([P[k][1][t] - P[k][0][t] for t in B]); bs = [rng.choice(d, len(d)).mean() for _ in range(4000)]
    good = int(((d > 0) if k == 'kept' else (d < 0)).sum())
    print(f"{a}-{b} {k:5s} mean {d.mean():+.2f} [{np.percentile(bs,2.5):+.2f},{np.percentile(bs,97.5):+.2f}] better {good}/12")
