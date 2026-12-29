"""t43b/fin43b.py NAME NPZ [NPZ..] [--var K]: table for the fixed setting REL_SET: em43 vs rel43b move / still / cannot-tell per class,
bands < 30 and 30-60 deg/s (rel verdict recomputed post-hoc from the evidence vectors of variant K, default the first)."""
import sys, numpy as np
sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/t43b'); import rel43b as RL, tune43b as TU
a = sys.argv[1:]; k = 0
if '--var' in a: k = int(a[a.index('--var') + 1]); a = a[:a.index('--var')]
name, fs = a[0], a[1:]
X = np.concatenate([np.load(f)['X'] for f in fs]); D = 3 + RL.NV
p = dict(RL.RP); p.update(RL.REL_SET); V = X[:, 7 + D * k + 3: 7 + D * k + 3 + RL.NV]; vr = TU.verdict_vec(V, p)
out = [f'### {name}: move / still / cannot-tell % (frames)', '| band | test | right | wrong |', '|---|---|---|---|']
for band, lo, hi in (('<30', 0, 30), ('30-60', 30, 60)):
    b = (X[:, 3] >= lo) & (X[:, 3] < hi)
    for nm, v in (('em43', X[:, 4]), ('rel', vr)):
        c = []
        for cl in (1, 0):
            s = b & (X[:, 2] == cl); n = s.sum()
            c.append(' / '.join(f'{100 * ((v == q) & s).sum() / max(n, 1):.1f}' for q in (1, 2, 0)) + f' ({n})')
        out.append(f'| {band} | {nm} | ' + ' | '.join(c) + ' |')
out.append(f'ms per frame: em43 {np.nanmean(X[:, 6]):.1f} (p95 {np.nanpercentile(X[:, 6], 95):.1f}), rel {np.nanmean(X[:, 7 + D * k + 2]):.1f} (p95 {np.nanpercentile(X[:, 7 + D * k + 2], 95):.1f})')
print('\n'.join(out))
