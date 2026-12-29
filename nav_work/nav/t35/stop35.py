"""t35/stop35.py SUF [TAGS...]: stopgap35 table (c3m3 lock-at-stop classes) for an arm (frames t35/sc, SUF 'c3c' = base t28/sc) + arm-vs-base."""
import sys, numpy as np
N = '/Users/samsung-pc/MicroduckLab/nav_work/nav'
suf = sys.argv[1]; TAGS = sys.argv[2:] or [f'{a}_l_s{s}' for a in ('t9b', 't9f1', 't9f2', 't9f12') for s in (37, 39, 42)]
B = [('locked at stop (<=0.2s)', 0.2), ('0.2-1s before', 1), ('1-3s before', 3), ('3-10s before', 10), ('>10s / never', 1e9)]
C = {b[0]: [0, 0, 0] for b in B}; V = 0
for tag in TAGS:
    fb = np.load(f'{N}/t28/sc/frames_{tag}_rp_c3c_v19.npz'); vis, onb = fb['vis'].astype(bool), fb['on'].astype(bool); n = len(vis)
    fa = np.load(f'{N}/t35/sc/frames_{tag}_rp_{suf}_v19.npz') if suf != 'c3c' else fb; ona = fa['on'].astype(bool)[:n]
    sp = np.load(f'{N}/t19/truth/{tag}.truth19.npz')['speed'][:n]; st = sp <= 0.1; V += vis.sum(); c = 0; cat = None
    for i in range(n):
        if st[i]:
            if c == 0:
                prev = np.nonzero(onb[:i])[0]; gap = (i - prev[-1]) / 15.0 if len(prev) else 1e9   # classes from the BASE run
                cat = next(b[0] for b in B if gap <= b[1])
            c += 1
            if c / 15.0 < 3 and vis[i]: C[cat][0] += 1; C[cat][1] += int(onb[i]); C[cat][2] += int(ona[i])
        else: c = 0
print(f'{suf} vs c3m3, classes by the base run, visible frames {V}')
for b, _ in B:
    t, o, a = C[b]; print(f'{b:26s} still<3s vis {t:5d} base on {100*o/max(t,1):5.1f}% lost {100*(t-o)/V:4.2f}% | arm on {100*a/max(t,1):5.1f}% lost {100*(t-a)/V:4.2f}% | recovered {100*(a-o)/max(t-o,1):+5.1f}% of base lost')
