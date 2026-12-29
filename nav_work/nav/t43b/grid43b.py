"""t43b/grid43b.py NPZ: post-hoc verdict grid (MF, NMIN, ANYMF) per evidence variant on slow frames (w < 30); prints settings with
wrong 'move' <= 10 % sorted by right 'move'. Tuning set only (NEW 12)."""
import sys, itertools, numpy as np
sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/t43b'); import rel43b as RL, tune43b as TU
z = np.load(sys.argv[1]); X = z['X']; var = list(z['var']); D = 3 + RL.NV
s = X[:, 3] < 30; r = s & (X[:, 2] == 1); w = s & (X[:, 2] == 0); em_r = 100 * (X[r, 4] == 1).mean()
print(f'em43 right move {em_r:.1f} wrong move {100 * (X[w, 4] == 1).mean():.1f}')
res = []
for k, vn in enumerate(var):
    V = X[:, 7 + D * k + 3: 7 + D * k + 3 + RL.NV]
    for mf, nm, am in itertools.product((0.05, 0.08, 0.1, 0.15, 0.2, 0.3), (2, 3, 4, 6), (0, 0.15, 0.25, 0.35, 0.5)):
        p = dict(RL.RP); p.update(MF=mf, NMIN=nm, ANYMF=am); v = TU.verdict_vec(V, p)
        res.append((100 * (v[r] == 1).mean(), 100 * (v[w] == 1).mean(), 100 * (v[r] == 2).mean(), 100 * (v[w] == 2).mean(), vn, mf, nm, am))
res.sort(key=lambda q: -q[0])
print('right move | wrong move | right still | wrong still | variant MF NMIN ANYMF')
for q in [q for q in res if q[1] <= 10][:15]: print(f'{q[0]:.1f} | {q[1]:.1f} | {q[2]:.1f} | {q[3]:.1f} | {q[4]} {q[5]} {q[6]} {q[7]}')
print('best right regardless:'); [print(f'{q[0]:.1f} | {q[1]:.1f} | {q[4]} {q[5]} {q[6]} {q[7]}') for q in res[:5]]
