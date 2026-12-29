"""t13d/holdent13d.py SUF: per hold episode, entry features (world foot shift, world bearing rate, bbox size ratio over the last W
tracked frames) and hold outcome (on / visible-wrong frames); threshold sweep."""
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
suf = sys.argv[1]; W = 10; E = []
for tag in TAGS:
    Z = np.load(f'{O}/frames_{tag}_rp_{suf}_v.npz'); on, vis = Z['on'], Z['vis']; n = len(on)
    Kr = [json.loads(l) for l in open(f'{O}/out/{tag}.trk_rp_{suf}.jsonl')][:n]
    sp = np.load(f'{R9}/{tag}.truth.npz')['speed'][:n]; P = np.load(f'out/pose_{tag}.npz'); Rc, Cc = P['Rc'], P['C']
    hold = lambda k: 'hold' in (Kr[k].get('tr') or [])
    i = 1
    while i < n:
        if hold(i) and not hold(i - 1):
            j = i
            while j < n and hold(j): j += 1
            fs, az, sz = [], [], []
            for q in range(i - 1, max(-1, i - 1 - W), -1):
                k = Kr[q]
                if k['st'] != 'track' or 'hold' in (k.get('tr') or []): break
                bb = k['bb']
                if not bb: continue
                if bb[3] < 630:
                    f = foot(Rc[q], Cc[q], (bb[0] + bb[2]) / 2, bb[3])
                    if f is not None: fs.append(f)
                r = ray(Rc[q], k['u'], k['v']); az.append(np.arctan2(r[1], r[0])); sz.append(max(bb[2] - bb[0], bb[3] - bb[1]) + 1)
            fm = None
            if len(fs) >= 4:
                X = np.array(fs[::-1]); h = len(X) // 2; fm = float(np.linalg.norm(np.median(X[h:], 0) - np.median(X[:h], 0)))
            br = float(abs(np.unwrap(az)[0] - np.unwrap(az)[-1]) / len(az)) if len(az) >= 4 else None
            lr = float(abs(np.log(sz[0] / sz[-1]))) if len(sz) >= 4 else None
            E.append(dict(on=int(on[i:j].sum()), vw=int((vis & ~on)[i:j].sum()), mv=int((sp[i:j] >= 0.05).sum()), L=j - i, fm=fm, br=br, lr=lr, sp0=float(sp[max(0,i-5):i].mean())))
            i = j
        else: i += 1
json.dump(E, open(f'out/holdent_{suf}.json', 'w'))
tot = lambda S, k: sum(e[k] for e in S)
print('all', len(E), 'on', tot(E, 'on'), 'vw', tot(E, 'vw'), 'mov', tot(E, 'mov') if False else tot(E, 'mv'), 'frames', tot(E, 'L'))
for FM in (None, 0.05, 0.1, 0.2):
    for BR in (None, 0.003, 0.006):
        for LR in (None, 0.15):
            keep = [e for e in E if (FM is None or e['fm'] is None or e['fm'] <= FM) and (BR is None or e['br'] is None or e['br'] <= BR) and (LR is None or e['lr'] is None or e['lr'] <= LR)]
            print(f'FM {FM} BR {BR} LR {LR}: eps {len(keep)} on {tot(keep,"on")} vw {tot(keep,"vw")} mov {tot(keep,"mv")} frames {tot(keep,"L")}')
