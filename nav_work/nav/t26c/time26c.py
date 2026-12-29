"""t26c/time26c.py: v3 step-check ms per frame (row field sf_ms, measured inside the sidecar loop): E-core proxy = trk_live26c REPLAY under
taskpolicy -b (chk/ecore_v3.jsonl, 1 process), and the live twin runs of t26cv (any core). Also the whole sidecar rs_ms/net_ms for scale."""
import json, glob, numpy as np
O = '/Users/samsung-pc/MicroduckLab/nav_work/nav/t26c'
def st(rows, k):
    x = np.array([r[k] for r in rows if r.get(k) is not None], float)
    return f'{k} mean {x.mean():.2f} median {np.median(x):.2f} p95 {np.percentile(x, 95):.2f} n {len(x)}' if len(x) else f'{k} n 0'
E = [json.loads(l) for l in open(f'{O}/chk/ecore_v3.jsonl')]
print('E-core (taskpolicy -b, replay t9b_l_s37):', st(E, 'sf_ms'), '|', st(E, 'rs_ms'), '|', st([r for r in E if r['net']], 'net_ms'))
L = [json.loads(l) for f in sorted(glob.glob(f'{O}/runs/t26cv_l_s*.live.jsonl')) for l in open(f)]
print('live twin runs t26cv (any core):', st(L, 'sf_ms'), '|', st(L, 'rs_ms'))
s = np.array([r['sf'][0] for r in L if r.get('sf')]); print('live sf status shares (0 none, 1 sensors kept, 2 corrected, 3 tex skip):', {k: round(float((s == k).mean()), 3) for k in range(4)})
