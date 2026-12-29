"""mover divergence t4d vs t5d: first time the truth mover paths differ by > 0.3 m; mover path length, still share"""
import json, numpy as np
R5 = '/Users/samsung-pc/MicroduckLab/nav_work/nav/t5/runs/'; R4 = '/Users/samsung-pc/MicroduckLab/nav_work/nav/t4/runs/'
def load(fn):
    T = []; P = []; D = []
    for l in open(fn):
        r = json.loads(l); f = r.get('follow') or {}; m = f.get('mover_w')
        if m: T.append(r['sim_t']); P.append(m); D.append(f.get('dist_t', 99))
    return np.array(T), np.array(P), np.array(D)
for mv in 'lu':
    for s in range(8, 14):
        ta, pa, da = load(f'{R4}t4d_{mv}_s{s}.jsonl'); tb, pb, db = load(f'{R5}t5d_{mv}_s{s}.jsonl')
        tt = np.arange(max(ta[0], tb[0]), min(ta[-1], tb[-1]), 0.5)
        ia = np.searchsorted(ta, tt).clip(0, len(ta) - 1); ib = np.searchsorted(tb, tt).clip(0, len(tb) - 1)
        d = np.hypot(*(pa[ia] - pb[ib]).T)
        k = np.argmax(d > 0.3) if (d > 0.3).any() else -1
        La = np.hypot(*np.diff(pa, axis=0).T).sum(); Lb = np.hypot(*np.diff(pb, axis=0).T).sum()
        print(f'{mv}_s{s}: diverge at t={tt[k] if k>=0 else None:}, mean sep after {d[k:].mean() if k>=0 else 0:.2f} m; mover path t4d {La:.0f} m t5d {Lb:.0f} m; median dist to robot t4d {np.median(da):.2f} t5d {np.median(db):.2f}; share dist<3 m t4d {np.mean(da<3):.2f} t5d {np.mean(db<3):.2f}')
