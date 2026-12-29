"""t13d/holdw13d.py SUF: hold episodes in T13a/T13d replays: truth speed at entry / during hold, and the world foot-point
spread of the lock over the last N tracked frames before the hold (foot = bottom-centre of the lock bbox on the floor)."""
import sys, json, numpy as np
sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/t7q')
from common import K
O = sys.argv[2] if len(sys.argv) > 2 else '/Users/samsung-pc/MicroduckLab/nav_work/nav/t13a'
R9 = '/Users/samsung-pc/MicroduckLab/nav_work/nav/t9/runs'
TAGS = [f'{a}_l_s{s}' for a in ('t9b', 't9f1', 't9f2', 't9f12') for s in (37, 39, 42)]
Ki = np.linalg.inv(K)
def foot(Rc, C, u, v):
    d = Rc @ (Ki @ np.array([u, v, 1.0]))
    if d[2] >= -1e-3: return None
    t = -C[2] / d[2]; return (C + t * d)[:2]
suf = sys.argv[1]; rows = []
for tag in TAGS:
    Z = np.load(f'{O}/frames_{tag}_rp_{suf}_v.npz'); on, vis = Z['on'], Z['vis']; n = len(on)
    K_ = [json.loads(l) for l in open(f'{O}/out/{tag}.trk_rp_{suf}.jsonl')][:n]
    T = np.load(f'{R9}/{tag}.truth.npz'); sp = T['speed'][:n]; P = np.load(f'out/pose_{tag}.npz')
    i = 1
    while i < n:
        hold = lambda k: 'hold' in (K_[k].get('tr') or [])
        if hold(i) and not hold(i - 1):
            j = i
            while j < n and hold(j): j += 1
            # tracked frames before
            fs = []
            q = i - 1
            while q >= 0 and K_[q]['st'] == 'track' and len(fs) < 12:
                bb = K_[q]['bb']
                if bb and bb[3] < 630:
                    f = foot(P['Rc'][q], P['C'][q], (bb[0] + bb[2]) / 2, bb[3])
                    if f is not None: fs.append(f)
                q -= 1
            spr = float(np.linalg.norm(fs[0] - fs[-1])) if len(fs) >= 4 else None
            mvf = float((sp[i:j] >= 0.05).mean()); sp0 = float(sp[max(0, i - 8):i].mean())
            # first moving frame inside the hold
            mv = np.nonzero(sp[i:j] >= 0.05)[0]
            rows.append(dict(tag=tag, i=i, len=j - i, sp0=round(sp0, 3), mvf=round(mvf, 2), first_mv=int(mv[0]) if len(mv) else None,
                             on=int(on[i:j].sum()), vis=int(vis[i:j].sum()), spread=None if spr is None else round(spr, 3), nf=len(fs),
                             dist=round(float(T['dist'][i]), 2)))
            i = j
        else: i += 1
json.dump(rows, open(f'out/holdw_{suf}.json', 'w'))
R = rows; L = np.array([r['len'] for r in R]); M = np.array([r['mvf'] for r in R])
print(suf, 'episodes', len(R), 'frames', L.sum(), 'moving frames', int((L * M).sum()), 'on', sum(r['on'] for r in R))
mv0 = np.array([r['sp0'] >= 0.05 for r in R])
print(' entry moving (sp0>=.05):', int(mv0.sum()), 'eps', int((L * M)[mv0].sum()), 'mov frames;  entry still:', int((~mv0).sum()), 'eps', int((L * M)[~mv0].sum()), 'mov frames (started later)')
for lab, sel in (('entry-moving', mv0), ('entry-still', ~mv0)):
    s = [r['spread'] for r, k in zip(R, sel) if k and r['spread'] is not None]
    print(' spread', lab, 'n', len(s), 'pcts 25/50/75/90', np.round(np.percentile(s, [25, 50, 75, 90]), 3) if s else None)
print(' no spread (bb at bottom / few frames):', sum(r['spread'] is None for r in R))
