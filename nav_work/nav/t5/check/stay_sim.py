"""1 m / 1 min rule replayed offline on logs (sample rule as follow.rs: on, (unseen < 1 s or hold), spread < 0.3; world
frame via odom/truth instead of the house frame): the closest a run came to a veto (max coverage with radius <= 1 m and
span >= 57 s), and truth: stretches where the mover (while it was the target, follow on) stayed within 1 m for >= 60 s"""
import json, glob, sys, numpy as np
def tow(od, tr, p):
    c, s = np.cos(od[2]), np.sin(od[2]); dx, dy = p[0] - od[0], p[1] - od[1]
    bx, by = c * dx + s * dy, -s * dx + c * dy; C, S = np.cos(tr[2]), np.sin(tr[2])
    return np.array([tr[0] + C * bx - S * by, tr[1] + S * bx + C * by])
pats = sys.argv[1:] or ['/Users/samsung-pc/MicroduckLab/nav_work/nav/t5/runs/t5d_[lu]_s*.jsonl']
for pat in pats:
  for fn in sorted(glob.glob(pat)):
    if fn.count('.') > 1: continue
    R = [json.loads(l) for l in open(fn) if l.startswith('{"d_odom')]
    H = []; best = (0, None); chk = -1e9; vet = []
    for r in R:
        f = r['follow']; t = r['sim_t']; e = f.get('est')
        if not f.get('on'): H = []; continue
        if e and (f.get('unseen', 99) < 1.0 or e.get('hold')) and e['spread'] < 0.3:
            H.append((t, tow(r['odom'], r['truth'], e['mode'])))
        while H and t - H[0][0] > 60: H.pop(0)
        if t - chk >= 0.5 and len(H) > 10 and t - H[0][0] >= 57:
            chk = t
            T = np.array([h[0] for h in H]); P = np.array([h[1] for h in H])
            cover = np.minimum(np.diff(T), 0.5).sum(); m = P.mean(0); rad = np.hypot(*(P - m).T).max()
            if rad <= 1.0 and cover > best[0]: best = (cover, round(r['t'], 1))
            if rad <= 1.0 and cover >= 24: vet.append(round(r['t'], 1)); H = []
    # truth: mover within 1 m of its running mean for 60 s while follow on (any lock state)
    T = np.array([r['sim_t'] for r in R]); M = np.array([r['follow'].get('mover_w') or [np.nan, np.nan] for r in R]); ON = np.array([bool(r['follow'].get('on')) for r in R])
    tl = []; i = 0
    for k in range(0, len(R), 8):
        j = np.searchsorted(T, T[k] + 60)
        if j >= len(R): break
        seg = M[k:j]; on = ON[k:j]
        if on.mean() > 0.9:
            c = np.nanmean(seg, 0)
            if np.nanmax(np.hypot(*(seg - c).T)) <= 1.0: tl.append(round(R[k]['t'], 0))
    print(fn.split('/')[-1], 'replayed vetoes', vet, '| closest: cover %.1f s at t %s' % best, '| truth stays >= 60 s while following start t', tl[:3], '...' if len(tl) > 3 else '')
