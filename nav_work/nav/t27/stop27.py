"""t27/stop27.py BASE ARM...: stopped-target kept (SHOLD's purpose): target visible, speed <= 0.1 m/s and still for < 3 s (45 frames);
% of those frames with the lock on the target, pooled and per-rec mean, paired rec-bootstrap 95% CI vs BASE (4000, seed 0)."""
import sys, os, numpy as np
N = '/Users/samsung-pc/MicroduckLab/nav_work/nav'
TAGS = [f'{a}_l_s{s}' for a in ('t9b', 't9f1', 't9f2', 't9f12') for s in (37, 39, 42)]
def fz(tag, a):
    for d in ('t27/sc', 't19/truth'):
        f = f'{N}/{d}/frames_{tag}_rp_{a}_v19.npz'
        if os.path.exists(f): return np.load(f)
def per(a):
    P = {}; num = den = 0
    for t in TAGS:
        z = fz(t, a); vis, on = z['vis'], z['on']; n = len(vis)
        sp = np.load(f'{N}/t19/truth/{t}.truth19.npz')['speed'][:n]; c = 0; ss = np.zeros(n)
        for i in range(n): c = c + 1 if sp[i] <= 0.1 else 0; ss[i] = c
        m = vis & (sp <= 0.1) & (ss < 45); P[t] = 100 * on[m].mean() if m.any() else np.nan; num += on[m].sum(); den += m.sum()
    return P, 100 * num / max(den, 1), den
b = sys.argv[1]; B, pb, nb = per(b); rng = np.random.default_rng(0)
print(f"STOPKEPT {b:6s} pooled {pb:5.1f}% (frames {nb}) rec-mean {np.nanmean(list(B.values())):5.1f}")
for a in sys.argv[2:]:
    A, pa, na = per(a); d = np.array([A[t] - B[t] for t in TAGS]); d = d[np.isfinite(d)]
    bs = [rng.choice(d, len(d)).mean() for _ in range(4000)]
    print(f"STOPKEPT {a:6s} pooled {pa:5.1f}% rec-mean {np.nanmean(list(A.values())):5.1f}  d {d.mean():+.2f} [{np.percentile(bs,2.5):+.2f},{np.percentile(bs,97.5):+.2f}] better {(d>0).sum()}/{len(d)}")
