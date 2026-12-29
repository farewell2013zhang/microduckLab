"""t43/sim43.py (copy of t39/sim39.py, output t40/res) ARM: vision-sim held-out, ARM vs c3m3 (fair36 masks), per domain + sim5 pooled + long, E and S; pooled %, diff [95 % seq-bootstrap CI].
Out t39/res/sim39_ARM.md / .json."""
import sys, json, numpy as np
N = '/Users/samsung-pc/MicroduckLab/nav_work/nav'; sys.path.insert(0, f'{N}/t36'); import fair36 as F
sys.path.insert(0, f'{N}/t31'); sys.path.insert(0, f'{N}/t34'); import sim31, sim34, fin31  # noqa
arm = sys.argv[1]; F.SIMDIRS = {'c3m3': ('t31/sc', 't34/sc'), arm: ('t31/sc', 't34/sc')}
T = np.load(f'{N}/t36/res/simtruth36.npz'); J = {}; L = []
def sload(a, st, dom):
    R = {}
    for q in sim31.seqs(dom):
        k = q.replace('/', '__')
        for d in F.SIMDIRS[a]:
            import os
            f = f'{N}/{d}/{k}_{st}_{a}.npz'
            if os.path.exists(f):
                z = np.load(f); vis, on, trk = z['vis'].astype(bool), z['on'].astype(bool), z['trk'].astype(bool)
                k3, fk, fk2, mov = F.masks(vis, T[f'{k}|speed'], float(T[f'{k}|fps']), T[f'{k}|still'], T[f'{k}|unk']); unk = T[f'{k}|unk']
                R[q] = np.array([on[k3].sum(), k3.sum(), on[fk].sum(), fk.sum(), on[fk2].sum(), fk2.sum(), (trk & ~on & ~unk).sum(), (trk & ~unk).sum()], float); break
    return R
M = (('kept3', 0, 1), ('fk', 2, 3), ('fk2', 4, 5), ('aw', 6, 7))
for st in ('E', 'S'):
    L.append(f'\n### step {st}: {arm} vs c3m3 (pooled base/arm diff [CI])\n| set | n | kept3 | fk | fk2 | AW/trk |\n|---|---|---|---|---|---|')
    for setname, doms in [(d, [d]) for d in fin31.DOMS] + [('sim5', fin31.DOMS), ('long', ['long'])]:
        B, A = {}, {}
        for dom in doms: B.update(sload('c3m3', st, dom)); A.update(sload(arm, st, dom))
        keys = [q for q in B if q in A]
        if not keys: continue
        b = np.array([B[q] for q in keys]); a = np.array([A[q] for q in keys]); n = len(keys)
        I = np.random.default_rng(0).integers(0, n, (4000, n)); cells = []; jj = {}
        for name, i0, i1 in M:
            rb = 100 * b[:, i0].sum() / max(b[:, i1].sum(), 1); ra = 100 * a[:, i0].sum() / max(a[:, i1].sum(), 1)
            dd = 100 * a[I, i0].sum(1) / np.maximum(a[I, i1].sum(1), 1) - 100 * b[I, i0].sum(1) / np.maximum(b[I, i1].sum(1), 1)
            lo, hi = np.percentile(dd, [2.5, 97.5]); jj[name] = (rb, ra, ra - rb, lo, hi); cells.append(f'{rb:.1f}/{ra:.1f} {ra - rb:+.2f} [{lo:+.2f},{hi:+.2f}]')
        L.append(f'| {setname} | {n} | ' + ' | '.join(cells) + ' |'); J[f'{st}_{setname}'] = jj
open(f'{N}/t43/res/sim43_{arm}.md', 'w').write('\n'.join(L) + '\n'); json.dump(J, open(f'{N}/t43/res/sim43_{arm}.json', 'w'), indent=1, default=float)
print('\n'.join(L))
