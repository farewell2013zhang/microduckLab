"""t33/sum33.py A B: T33 net-level table on the 12 twin tuning recs (t22/res/net_{A,B}_TAG.npz from net22.py, chains from
res/chains_{A,B}_twin.json of diag33.py). Rows: false blobs/frame (raw nf0), blob-frames in chains >= 23 net frames per net frame,
chains >= 23, longest chain, mover recall (visible, > 0.1 m/s), stopped det (visible, <= 0.1 m/s) split by time stopped < 3 s / >= 3 s,
close-big recall (moving, dist < 1 m), recall by distance. Paired per rec B - A, rec-bootstrap 95 % CI (4000, seed 0), n better.
HANDOFF condition for a 2nd training: long-chain rate change <= -30 % AND mover recall diff >= -2 points. -> res/sum33_A_B.json"""
import sys, json, numpy as np
N = '/Users/samsung-pc/MicroduckLab/nav_work/nav'
A, B = sys.argv[1], sys.argv[2]
TAGS = [f'{a}_l_s{s}' for a in ('t9b', 't9f1', 't9f2', 't9f12') for s in (37, 39, 42)]
D = {n: {t: dict(np.load(f'{N}/t22/res/net_{n}_{t}.npz')) for t in TAGS} for n in (A, B)}
CH = {n: json.load(open(f'{N}/t33/res/chains_{n}_twin.json')) for n in (A, B)}


def stopped_for(z):
    i, sp = z['i'], z['speed']; out = np.zeros(len(i)); s0 = None
    for k in range(len(i)):
        if sp[k] <= 0.1:
            s0 = i[k] if s0 is None else s0; out[k] = (i[k] - s0) / 15.0
        else:
            s0 = None
    return out


def m_rec(z): return z['vis'] & ~z['unk'].astype(bool) & (z['speed'] > 0.1)
def m_stp(z): return z['vis'] & ~z['unk'].astype(bool) & (z['speed'] <= 0.1)


MET = {
    'false blobs/frame (raw)': (lambda z, n, t: (CH[n]['rec_inlong'][t][2], CH[n]['rec_inlong'][t][1]), False, 1),
    'false blobs/frame (net22 nf0)': (lambda z, n, t: (z['nf0'].sum(), len(z['i'])), False, 1),
    'blob-frames in chains>=23 /frame': (lambda z, n, t: tuple(CH[n]['rec_inlong'][t][:2]), False, 1),
    'mover recall % (moving >0.1)': (lambda z, n, t: (z['det'][m_rec(z)].sum(), m_rec(z).sum()), True, 100),
    'stopped det % (all)': (lambda z, n, t: (z['det'][m_stp(z)].sum(), m_stp(z).sum()), True, 100),
    'stopped det % (<3 s)': (lambda z, n, t: (z['det'][m_stp(z) & (stopped_for(z) < 3)].sum(), (m_stp(z) & (stopped_for(z) < 3)).sum()), True, 100),
    'stopped det % (>=3 s)': (lambda z, n, t: (z['det'][m_stp(z) & (stopped_for(z) >= 3)].sum(), (m_stp(z) & (stopped_for(z) >= 3)).sum()), True, 100),
    'close-big recall % (moving, <1 m)': (lambda z, n, t: (z['det'][m_rec(z) & (z['dist'] < 1)].sum(), (m_rec(z) & (z['dist'] < 1)).sum()), True, 100),
    'recall % moving 1-2 m': (lambda z, n, t: (z['det'][m_rec(z) & (z['dist'] >= 1) & (z['dist'] < 2)].sum(), (m_rec(z) & (z['dist'] >= 1) & (z['dist'] < 2)).sum()), True, 100),
    'recall % moving >=2 m': (lambda z, n, t: (z['det'][m_rec(z) & (z['dist'] >= 2)].sum(), (m_rec(z) & (z['dist'] >= 2)).sum()), True, 100),
}
rng = np.random.default_rng(0); out = {}; lines = [f'T33 net level, 12 twin tuning recs: {A} -> {B} (pooled; paired per-rec diff mean, 95% CI, n better/12)']
for k, (f, hi, sc) in MET.items():
    pa = [f(D[A][t], A, t) for t in TAGS]; pb = [f(D[B][t], B, t) for t in TAGS]
    va = sc * sum(a for a, _ in pa) / max(sum(b for _, b in pa), 1); vb = sc * sum(a for a, _ in pb) / max(sum(b for _, b in pb), 1)
    ok = [j for j in range(12) if pa[j][1] > 0 and pb[j][1] > 0]
    d = np.array([sc * (pb[j][0] / pb[j][1] - pa[j][0] / pa[j][1]) for j in ok])
    bs = [rng.choice(d, len(d)).mean() for _ in range(4000)] if len(d) else [0]
    nb = int(((d > 0) if hi else (d < 0)).sum())
    out[k] = dict(A=va, B=vb, n=int(sum(b for _, b in pa)), diff=float(d.mean()) if len(d) else 0, lo=float(np.percentile(bs, 2.5)), hi=float(np.percentile(bs, 97.5)), better=nb, recs=len(d))
    lines.append(f"{k:36s} {A} {va:8.3f}  {B} {vb:8.3f}  n {out[k]['n']:6d}  diff {out[k]['diff']:+7.3f} [{out[k]['lo']:+.3f}, {out[k]['hi']:+.3f}]  better {nb}/{len(d)}")
for n in (A, B):
    L = [c['n'] for c in CH[n]['chains'] if c['n'] >= 23]
    lines.append(f"{n}: chains>=23 {len(L)}, longest {max(L) if L else 0}, aw on long-chain {CH[n].get('aw_on_longchain')} / aw {CH[n].get('aw_total')}")
lc = out['blob-frames in chains>=23 /frame']; rc = out['mover recall % (moving >0.1)']
chg = 100 * (lc['B'] / max(lc['A'], 1e-9) - 1)
cond = chg <= -30 and rc['diff'] >= -2
lines.append(f"HANDOFF condition (2nd training): long-chain rate change {chg:+.1f} % (need <= -30), mover recall diff {rc['diff']:+.2f} (need >= -2) -> {'MET' if cond else 'NOT MET'}")
out['_cond'] = dict(longchain_change_pct=chg, recall_diff=rc['diff'], met=bool(cond))
print('\n'.join(lines)); json.dump(out, open(f'{N}/t33/res/sum33_{A}_{B}.json', 'w'), indent=1)
open(f'{N}/t33/res/sum33_{A}_{B}.txt', 'w').write('\n'.join(lines) + '\n')
