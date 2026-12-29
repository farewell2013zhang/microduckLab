"""t43b/sum43b.py OUT.npz [...]: shares of move / still / cannot-tell per class (right / wrong) for em43 and every rel43b variant, by
camera-turn band (< 30, 30-60 deg/s); pooled over the given files; plus ms per frame (mean / p95) and cannot-tell reasons (wrong, < 30)."""
import sys, numpy as np
Xs = []; var = None; reasons = None
for f in sys.argv[1:]:
    z = np.load(f); Xs.append(z['X']); var = list(z['var']); reasons = list(z['reasons'])
X = np.concatenate(Xs); out = []
def sh(v, s): n = s.sum(); return n, [100 * ((v == k) & s).sum() / max(n, 1) for k in (1, 2, 0)]
for band, lo, hi in (('<30', 0, 30), ('30-60', 30, 60)):
    b = (X[:, 3] >= lo) & (X[:, 3] < hi)
    out.append(f'\n#### turn {band} deg/s: move / still / cannot-tell %  (n frames)\n| test | right | wrong |\n|---|---|---|')
    import sys as _s; _s.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/t43b'); import rel43b as _RL
    D = 3 + _RL.NV; cols = [('em43', 4, 5, 6)] + [(v, 7 + D * k, 8 + D * k, 9 + D * k) for k, v in enumerate(var)]
    for nm, cv, cr, cm in cols:
        cells = []
        for c in (1, 0):
            n, s3 = sh(X[:, cv], b & (X[:, 2] == c)); cells.append(f'{s3[0]:.1f} / {s3[1]:.1f} / {s3[2]:.1f} ({n})')
        out.append(f'| {nm} | ' + ' | '.join(cells) + ' |')
for nm, cv, cr, cm in cols:
    s = (X[:, 3] < 30) & (X[:, 2] == 0) & (X[:, cv] == 0); r = X[s, cr].astype(int)
    u, c = np.unique(r, return_counts=True)
    out.append(f'{nm}: ms mean {X[:, cm].mean():.1f} p95 {np.percentile(X[:, cm], 95):.1f} | wrong<30 cannot-tell reasons ' + ', '.join(f'{reasons[a]} {b}' for a, b in zip(u, c)))
print('\n'.join(out))
