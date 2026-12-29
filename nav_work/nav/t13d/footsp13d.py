"""t13d/footsp13d.py SUF: on tracked+on-target frames, world speed estimates of the lock vs truth speed (AUC still/moving)."""
import sys, json, numpy as np
sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/t7q')
from common import K
O = '/Users/samsung-pc/MicroduckLab/nav_work/nav/t13a'; R9 = '/Users/samsung-pc/MicroduckLab/nav_work/nav/t9/runs'
TAGS = [f'{a}_l_s{s}' for a in ('t9b', 't9f1', 't9f2', 't9f12') for s in (37, 39, 42)]
Ki = np.linalg.inv(K)
def ray(Rc, u, v): return Rc @ (Ki @ np.array([u, v, 1.0]))
def foot(Rc, C, u, v):
    d = ray(Rc, u, v)
    if d[2] >= -1e-3: return None
    return (C + (-C[2] / d[2]) * d)[:2]
def auc(a, b):
    a, b = np.asarray(a), np.asarray(b); x = np.concatenate([a, b]); r = x.argsort().argsort()
    return (r[len(a):].sum() - len(b) * (len(b) - 1) / 2) / (len(a) * len(b))
suf = sys.argv[1]; W = int(sys.argv[2]) if len(sys.argv) > 2 else 10
res = {k: ([], []) for k in ('foot_fit', 'foot_med', 'pxvel', 'bear', 'cen_fit')}
for tag in TAGS:
    Z = np.load(f'{O}/frames_{tag}_rp_{suf}_v.npz'); on = Z['on']; n = len(on)
    Kr = [json.loads(l) for l in open(f'{O}/out/{tag}.trk_rp_{suf}.jsonl')][:n]
    sp = np.load(f'{R9}/{tag}.truth.npz')['speed'][:n]; P = np.load(f'out/pose_{tag}.npz'); Rc, Cc = P['Rc'], P['C']
    ft = [None] * n; ce = [None] * n
    for i, k in enumerate(Kr):
        if k['st'] == 'track' and k['bb'] and 'hold' not in (k.get('tr') or []):
            bb = k['bb']
            if bb[3] < 630: ft[i] = foot(Rc[i], Cc[i], (bb[0] + bb[2]) / 2, bb[3])
            ce[i] = (k['u'], k['v'])
    for i in range(W, n):
        if not on[i] or Kr[i]['st'] != 'track' or Kr[i]['id'] != Kr[i - W]['id']: continue
        mv = int(sp[i] >= 0.05)
        if sp[i] < 0.05 and sp[i] > 0.02: continue
        fs = [(q, ft[q]) for q in range(i - W, i + 1) if ft[q] is not None]
        if len(fs) >= W // 2:
            t = np.array([q for q, _ in fs], float); X = np.array([f for _, f in fs])
            A = np.c_[t - t.mean(), np.ones(len(t))]; c = np.linalg.lstsq(A, X, rcond=None)[0]
            res['foot_fit'][mv].append(np.linalg.norm(c[0]) * 15)
            res['foot_med'][mv].append(np.linalg.norm(np.median(X[len(X)//2:], 0) - np.median(X[:len(X)//2], 0)))
        vx = Kr[i]; uu = [ce[q] for q in range(i - W, i + 1) if ce[q] is not None]
        if len(uu) >= W // 2:
            # world bearing change (azimuth of the lock ray) per frame
            az = [np.arctan2(*ray(Rc[q], *ce[q])[:2][::-1]) for q in range(i - W, i + 1) if ce[q] is not None]
            az = np.unwrap(az); res['bear'][mv].append(abs(az[-1] - az[0]) / len(az))
            pv = np.diff(np.array(uu), axis=0); res['pxvel'][mv].append(np.linalg.norm(pv.mean(0)))
for k, (a, b) in res.items():
    if a and b: print(f'{k:9s} still n {len(a):5d} med {np.median(a):.3f} p90 {np.percentile(a,90):.3f} | moving n {len(b):5d} med {np.median(b):.3f} p25 {np.percentile(b,25):.3f} | AUC {auc(a,b):.3f}')
