"""t22/netsum22.py A B: net-level table from t22/res/net_{A,B}_TAG.npz (net22.py), 12 tuning recs pooled.
Recall = detected share of net frames with the target visible and moving (> 0.1 m/s); 'stopped det' same for visible, speed <= 0.1.
False blobs per net frame: raw / F1-gate level (epi mean >= 0.1) / strong (epi mean >= 4). Splits by target distance, by true camera
turn deg/frame (false blobs over ALL net frames in that turn bin), moving vs stopped. Paired per rec: B better n/12, rec-bootstrap 95% CI."""
import sys, os, numpy as np
N = '/Users/samsung-pc/MicroduckLab/nav_work/nav'
A, B = sys.argv[1], sys.argv[2]
TAGS = [f'{a}_l_s{s}' for a in ('t9b', 't9f1', 't9f2', 't9f12') for s in (37, 39, 42)]
L = lambda n: {t: dict(np.load(next(p for p in (f'{N}/t26b/res/net_{n}_{t}.npz', f'{N}/t24/res/net_{n}_{t}.npz', f'{N}/t22/res/net_{n}_{t}.npz') if os.path.exists(p)))) for t in TAGS}
D = {A: L(A), B: L(B)}
DB = [(0, 1), (1, 2), (2, 4), (4, 99)]; TB = [(0, 1), (1, 3), (3, 5), (5, 99)]
rng = np.random.default_rng(0)


def pool(n, f):
    num = den = 0.0
    for t in TAGS:
        a, b = f(D[n][t]); num += a; den += b
    return 100 * num / max(den, 1) if 'pct' else num / max(den, 1)


def rec(z, sel=None):
    m = z['vis'] & (z['speed'] > 0.1)
    if sel is not None: m = m & sel(z)
    return z['det'][m].sum(), m.sum()


def stp(z, sel=None):
    m = z['vis'] & (z['speed'] <= 0.1)
    if sel is not None: m = m & sel(z)
    return z['det'][m].sum(), m.sum()


def fb(k, sel=None):
    def f(z):
        m = np.ones(len(z['i']), bool) if sel is None else sel(z)
        return z[k][m].sum(), m.sum()
    return f


def paired(f, better_high):
    d = []
    for t in TAGS:
        a, b = f(D[A][t]); c, e = f(D[B][t])
        d.append(c / max(e, 1) - a / max(b, 1))
    d = np.array(d); bs = [rng.choice(d, len(d)).mean() for _ in range(4000)]
    nb = int(((d > 0) if better_high else (d < 0)).sum())
    return d.mean(), np.percentile(bs, 2.5), np.percentile(bs, 97.5), nb


def row(label, fa, scale=100, fmt='{:6.1f}'):
    va = [None, None]
    for j, n in enumerate((A, B)):
        num = den = 0
        for t in TAGS:
            a, b = fa(D[n][t]); num += a; den += b
        va[j] = (scale * num / max(den, 1), den)
    return f"{label:28s} " + ' | '.join(f"{n} {fmt.format(v)} (n {int(d)})" for n, (v, d) in zip((A, B), va))


print(f"T22 net level, 12 tuning recs, REALSTEP=real nets as cached, TRUTH=v19. A={A} B={B}")
print(row('mover recall %', rec)); print(row('stopped-target det %', stp))
for k, lab in (('nf0', 'false blobs/frame raw'), ('nf1', 'false blobs/frame gate0.1'), ('nf2', 'false blobs/frame strong4')):
    print(row(lab, fb(k), 1, '{:6.3f}'))
print(row('false px/frame raw', fb('fpx'), 1, '{:6.0f}'))
for lo, hi in DB:
    s = lambda z, lo=lo, hi=hi: (z['dist'] >= lo) & (z['dist'] < hi)
    print(row(f'recall dist {lo}-{hi} m', lambda z, s=s: rec(z, s)) + '   ' + row('stopped det', lambda z, s=s: stp(z, s))[29:])
    print(row(f'  strong false/fr dist {lo}-{hi}', fb('nf2', lambda z, s=s: s(z) & z['inv']), 1, '{:6.3f}'))
for lo, hi in TB:
    s = lambda z, lo=lo, hi=hi: (z['turn'] >= lo) & (z['turn'] < hi)
    print(row(f'recall turn {lo}-{hi} deg/fr', lambda z, s=s: rec(z, s)))
    print(row(f'  false/fr raw turn {lo}-{hi}', fb('nf0', s), 1, '{:6.3f}') + '   ' + row('gate', fb('nf1', s), 1, '{:6.3f}')[29:] + '   ' + row('strong', fb('nf2', s), 1, '{:6.3f}')[29:])
s_tin = lambda z: z['inv']; s_tout = lambda z: ~z['inv']
print(row('false/fr strong, target in view', fb('nf2', s_tin), 1, '{:6.3f}')); print(row('false/fr strong, target out', fb('nf2', s_tout), 1, '{:6.3f}'))
print(f"paired per rec ({B} - {A}), better n/12, bootstrap 95% CI over recs:")
for lab, f, hb in (('mover recall', lambda z: rec(z), True), ('stopped det', lambda z: stp(z), True), ('false raw', fb('nf0'), False),
                   ('false gate', fb('nf1'), False), ('false strong', fb('nf2'), False)):
    m, lo, hi, nb = paired(f, hb); sc = 100 if 'recall' in lab or 'det' in lab else 1
    print(f"  {lab:14s} {sc*m:+7.3f} [{sc*lo:+.3f},{sc*hi:+.3f}] better {nb}/12")
# --- T23 additions: recall by target speed bins (target visible), stopped-under-3 s detection, still >= 3 s flagged
SB = [(0, 0.05), (0.05, 0.1), (0.1, 0.3), (0.3, 99)]
for lo, hi in SB:
    print(row(f'det speed {lo}-{hi} m/s', lambda z, lo=lo, hi=hi: (z['det'][z['vis'] & (z['speed'] >= lo) & (z['speed'] < hi)].sum(), (z['vis'] & (z['speed'] >= lo) & (z['speed'] < hi)).sum())))
hs = lambda z: 'still' in z
print(row('stopped <3 s det %', lambda z: (z['det'][z['vis'] & (z['speed'] <= 0.1) & (z['still'] < 3)].sum(), (z['vis'] & (z['speed'] <= 0.1) & (z['still'] < 3)).sum()) if hs(z) else (0, 0)))
print(row('stopped >=3 s det %', lambda z: (z['det'][z['vis'] & (z['speed'] <= 0.1) & (z['still'] >= 3)].sum(), (z['vis'] & (z['speed'] <= 0.1) & (z['still'] >= 3)).sum()) if hs(z) else (0, 0)))
for lab, f, hb in (('stopped<3s det', lambda z: (z['det'][z['vis'] & (z['speed'] <= 0.1) & (z['still'] < 3)].sum(), (z['vis'] & (z['speed'] <= 0.1) & (z['still'] < 3)).sum()), True),
                   ('det v<0.05', lambda z: (z['det'][z['vis'] & (z['speed'] < 0.05)].sum(), (z['vis'] & (z['speed'] < 0.05)).sum()), True),
                   ('det v>0.3', lambda z: (z['det'][z['vis'] & (z['speed'] >= 0.3)].sum(), (z['vis'] & (z['speed'] >= 0.3)).sum()), True)):
    try:
        m, lo, hi, nb = paired(f, hb); print(f"  {lab:14s} {100*m:+7.3f} [{100*lo:+.3f},{100*hi:+.3f}] better {nb}/12")
    except KeyError: pass
