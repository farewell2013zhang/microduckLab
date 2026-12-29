"""t43/slow43.py SET BASE ARM: AW/trk on slow-camera frames (truth rotation 5-frame mean, as t40/slow40.py) from real replays
(t28/sc/frames_TAG_rp_X_v38.npz). Pooled AW/trk per band for BASE and ARM, rec-mean diff with 95 % bootstrap CI over recordings."""
import sys, numpy as np
sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/t43'); import ana43 as A
N = A.N; s, base, arm = sys.argv[1], sys.argv[2], sys.argv[3]
rng = np.random.default_rng(0); out = [f'### slow-frame AW/trk, twin {s}: {base} vs {arm}', '| band | pooled base | pooled arm | rec-mean diff [CI] | tracked frames base/arm |', '|---|---|---|---|---|']
D = {}
for t in A.tags(s):
    zb = np.load(f'{N}/t28/sc/frames_{t}_rp_{base}_v38.npz'); za = np.load(f'{N}/t28/sc/frames_{t}_rp_{arm}_v38.npz')
    n = min(len(zb['trk']), len(za['trk'])); r = A.rate(t, n); D[t] = (zb, za, r, n)
for lab, X in (('all', 1e9), ('<60', 60), ('<30', 30)):
    Tb = Wb = Ta = Wa = 0; d = []
    for t, (zb, za, r, n) in D.items():
        m = r < X
        tb = zb['trk'][:n].astype(bool) & m; wb = tb & ~zb['on'][:n].astype(bool); ta = za['trk'][:n].astype(bool) & m; wa = ta & ~za['on'][:n].astype(bool)
        Tb += tb.sum(); Wb += wb.sum(); Ta += ta.sum(); Wa += wa.sum()
        if tb.sum() and ta.sum(): d.append(100 * wa.sum() / ta.sum() - 100 * wb.sum() / tb.sum())
    d = np.array(d); bs = [rng.choice(d, len(d)).mean() for _ in range(4000)]
    out.append(f'| {lab} | {100 * Wb / max(Tb, 1):.1f} | {100 * Wa / max(Ta, 1):.1f} | {d.mean():+.2f} [{np.percentile(bs, 2.5):+.2f},{np.percentile(bs, 97.5):+.2f}] | {Tb}/{Ta} |')
print('\n'.join(out))
