"""t36/fair36.py [twin|sim|all]: FAIR keep metric (T36, user-approved idea) and rescoring of existing arms (no new runs).

fk frame (twin, 15 fps): target visible AND (moving, or still < 3 s; still run as in fin29: speed <= 0.1 m/s) AND within the last
45 frames (incl. current) the target was visible while moving (truth speed > 0.1 m/s) on >= 15 frames.  fk = % of those frames on target.
fk2: same with >= 30 of 45.  Other fps (sim): windows scale with time (1 s / 2 s of the last 3 s).
Lost split: fk frames not on target, target moving (speed > 0.1) vs still < 3 s; and of those, locked on a wrong thing (trk & ~on).
Twin: 12 tuning recs, per-recording %, mean over recordings, paired diff arm - base, recording bootstrap 95 % CI (4000, seed 0),
n better /12 (fin29/fin34 style).  kept3 / AW/trk / vw from the same frame files (fin29 definitions) for reference.
Sim: 5 held-out domains + long (t31/t31b/t34/t35 sc npz: vis/on/trk/unk), truth speed/still_s cached by t36/simtruth36.py;
pooled ratios, sequence bootstrap (fin31 style), base c3m3. Writes t36/res/fair36_{twin,sim}.json and prints markdown."""
import sys, os, json, numpy as np
N = '/Users/samsung-pc/MicroduckLab/nav_work/nav'; sys.path.insert(0, f'{N}/t18')
import m17
TRUTH = f'{N}/t19/truth'
C3M3 = ('t28/sc', 'c3c'); C3 = ('t19/truth', 'c3r')
# (label, dir, arm, base) -- pre-m3 arms (T24-T27 variants) are compared with their own base c3 (= c3r; t27 c3m has 0 row diffs)
ARMS = [('T27 m3 = c3m3 vs c3', 't28/sc', 'c3c', C3)]
ARMS += [(f'T24 {a}', 't24/sc', a, C3) for a in ('c3s0', 'fa15', 'fa30', 'fa60', 'fb15', 'fb30', 'fb60', 'fb60_s0')]
ARMS += [(f'T25 {a}', 't25/sc', a, C3) for a in ('g1_60', 'g2_60', 'g3_30', 'g3_60')]
ARMS += [(f'T26 {a}', 't26/sc', a, C3) for a in ('m06', 'm2', 'm4', 'sf06', 't4', 'tw4')]
ARMS += [(f'T26b {a}', 't26b/sc', a, C3) for a in ('m4r', 'v1', 'v2', 'v3', 'v4')]
ARMS += [(f'T27 {a}', 't27/sc', a, C3) for a in ('m1', 'm2', 'm3')]
ARMS += [(f'T28 {a}', 't28/sc', a, C3M3) for a in ('nt', 's3', 's3t', 's4')]
ARMS += [(f'T29 {a}', 't29/sc', a, C3M3) for a in ('b3', 'b4', 'tof', 'nt4', 'lg')]
ARMS += [(f'T33 {a}', 't29/sc', a, C3M3) for a in ('bf33', 'bf33r')]
ARMS += [(f'T30 {a}', 't30/sc', a, C3M3) for a in ('m5a3', 'm5a4', 'm5a5', 'm6a3', 'm6a4', 'm6a5', 'm8a3', 'm8a4', 'tm5a3', 'tm6a3',
                                                     'd4', 'd5', 'ds4', 'ds5', 'tq3', 'tq4')]
ARMS += [(f'T31b {a}', 't31b/sc', a, C3M3) for a in ('f60', 'f60b4', 'f60d4', 'f60m5a3', 'f60nt4', 'f60tm5a3', 'f60tof', 'f30b4', 'f30nt4')]
ARMS += [(f'T34 {a}', 't34/sc', a, C3M3) for a in ('p5', 'p10', 'p20', 'tp5', 'tp10', 'tp20', 'v5', 'v10', 'v20', 'tv5', 'tv10', 'tv20')]
ARMS += [(f'T35 {a}', 't35/sc', a, C3M3) for a in ('E45', 'E45g', 'E45n', 'E6', 'EA', 'EV', 'EV6', 'EVd', 'EVg', 'PA', 'PAd')]


def masks(vis, sp, fps=15.0, still=None, unk=None):
    """returns (kept3 mask, fk mask, fk2 mask, moving)"""
    n = len(vis); mov = sp > 0.1
    if still is None:
        ss = np.zeros(n); c = 0
        for i in range(n): c = c + 1 if not mov[i] else 0; ss[i] = c / fps
    else: ss = still
    base = vis & (ss < 3.0)
    if unk is not None: base &= ~unk
    W = int(round(3 * fps)); vm = np.r_[0, np.cumsum(vis & mov)]; cnt = vm[1:] - vm[np.maximum(np.arange(1, n + 1) - W, 0)]
    return base, base & (cnt >= round(1 * fps)), base & (cnt >= round(2 * fps)), mov


def rec(path, tag):
    z = np.load(path); vis, on, trk = z['vis'].astype(bool), z['on'].astype(bool), z['trk'].astype(bool); n = len(vis)
    sp = np.load(f'{TRUTH}/{tag}.truth19.npz')['speed'][:n]; k3, fk, fk2, mov = masks(vis, sp)
    lost = fk & ~on
    return dict(kept3=100 * on[k3].mean(), fk=100 * on[fk].mean(), fk2=100 * on[fk2].mean(), aw=100 * (trk & ~on).sum() / max(trk.sum(), 1),
                vw=100 * (trk & vis & ~on).sum() / max((trk & vis).sum(), 1),
                c=dict(k3=int(k3.sum()), k3on=int(on[k3].sum()), fk=int(fk.sum()), fkon=int(on[fk].sum()), fk2=int(fk2.sum()), fk2on=int(on[fk2].sum()),
                       lost_mov=int((lost & mov).sum()), lost_still=int((lost & ~mov).sum()), lost_wrong=int((lost & trk).sum())))


def load(d, a):
    R = {}
    for t in m17.RECS:
        f = f'{N}/{d}/frames_{t}_rp_{a}_v19.npz'
        if os.path.exists(f): R[t] = rec(f, t)
    return R


def diff(B, A, k, rng):
    d = np.array([A[t][k] - B[t][k] for t in m17.RECS]); bs = [rng.choice(d, len(d)).mean() for _ in range(4000)]
    good = int(((d < 0) if k in ('aw', 'vw') else (d > 0)).sum())
    return float(d.mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5)), good


def pooled(R):
    s = lambda k: sum(R[t]['c'][k] for t in R)
    return dict(kept3=100 * s('k3on') / s('k3'), n3=s('k3'), fk=100 * s('fkon') / s('fk'), nfk=s('fk'), fk2=100 * s('fk2on') / s('fk2'), nfk2=s('fk2'),
                lost_mov=s('lost_mov'), lost_still=s('lost_still'), lost_wrong=s('lost_wrong'))


def twin():
    cache = {}; J = {'arms': {}, 'missing': []}
    for b in (C3M3, C3):
        cache[b] = load(*b); assert len(cache[b]) == 12, b
        m = lambda k: np.mean([cache[b][t][k] for t in m17.RECS])
        J[f'base_{b[1]}'] = dict(pooled=pooled(cache[b]), per_rec_mean={k: float(m(k)) for k in ('kept3', 'fk', 'fk2', 'aw', 'vw')},
                                 per_rec={t: {k: cache[b][t][k] for k in ('kept3', 'fk', 'fk2')} for t in m17.RECS})
    for b in (C3M3, C3):
        p = J[f'base_{b[1]}']['pooled']; q = J[f'base_{b[1]}']['per_rec_mean']
        print(f"base {b[1]}: pooled kept3 {p['kept3']:.1f} % of {p['n3']} | fk {p['fk']:.1f} % of {p['nfk']} | fk2 {p['fk2']:.1f} % of {p['nfk2']} | "
              f"fk lost moving {p['lost_mov']} still<3s {p['lost_still']} (of lost: locked on wrong {p['lost_wrong']}) | per-rec mean kept3 {q['kept3']:.1f} "
              f"fk {q['fk']:.1f} fk2 {q['fk2']:.1f} AW {q['aw']:.1f} vw {q['vw']:.1f}")
    print('\n| arm | base | kept3 d [CI] n+ | fk d [CI] n+ | fk2 d [CI] n+ | AW/trk d [CI] n+ | vw d | flag |\n|---|---|---|---|---|---|---|---|')
    for lab, d, a, b in ARMS:
        A = load(d, a)
        if len(A) < 12: J['missing'].append(f'{lab} ({d} {a}: {len(A)}/12)'); continue
        rng = np.random.default_rng(0); B = cache[b]; r = {k: diff(B, A, k, rng) for k in ('kept3', 'fk', 'fk2', 'aw', 'vw')}
        f = lambda k: f"{r[k][0]:+5.2f} [{r[k][1]:+5.2f},{r[k][2]:+5.2f}] {r[k][3]}"
        old = 'k3+' if r['kept3'][1] > 0 else ('k3-' if r['kept3'][2] < 0 else 'k3~')
        new = 'fk+' if r['fk'][1] > 0 else ('fk-' if r['fk'][2] < 0 else 'fk~')
        flag = (old + '/' + new) if (old[2] != new[2]) else ''
        print(f"| {lab} | {b[1]} | {f('kept3')} | {f('fk')} | {f('fk2')} | {f('aw')} | {r['vw'][0]:+5.2f} | {flag} |")
        J['arms'][lab] = dict(dir=d, arm=a, base=b[1], **{k: r[k] for k in r}, flag=flag, pooled=pooled(A))
    print('\nmissing / deleted (<12 frame files):', '; '.join(J['missing']) or 'none')
    json.dump(J, open(f'{N}/t36/res/fair36_twin.json', 'w'), indent=1, default=float)


SIMDIRS = {'c3m3': ('t31/sc', 't34/sc'), 'c3': ('t31/sc',), 'bf33': ('t31/sc',), 'p5': ('t34/sc',), 'v5': ('t34/sc',), 'v20': ('t34/sc',),
           'EVd': ('t35/sc',), 'f60': ('t31b/sc',), 'f60d4': ('t31b/sc',), 'f60m5a3': ('t31b/sc',), 'f60nt4': ('t31b/sc',), 'f30nt4': ('t31b/sc',)}


def sim():
    sys.path.insert(0, f'{N}/t31'); sys.path.insert(0, f'{N}/t34'); import sim31, sim34, fin31  # noqa
    T = np.load(f'{N}/t36/res/simtruth36.npz'); J = {}
    def sload(arm, st, dom):
        R = {}
        for q in sim31.seqs(dom):
            k = q.replace('/', '__')
            for d in SIMDIRS[arm]:
                f = f'{N}/{d}/{k}_{st}_{arm}.npz'
                if os.path.exists(f):
                    z = np.load(f); vis, on, trk = z['vis'].astype(bool), z['on'].astype(bool), z['trk'].astype(bool)
                    sp, still, unk, fps = T[f'{k}|speed'], T[f'{k}|still'], T[f'{k}|unk'], float(T[f'{k}|fps'])
                    k3, fk, fk2, mov = masks(vis, sp, fps, still, unk)
                    R[q] = np.array([on[k3].sum(), k3.sum(), on[fk].sum(), fk.sum(), on[fk2].sum(), fk2.sum(), (trk & ~on & ~unk).sum(), (trk & ~unk).sum(),
                                     (fk & ~on & mov).sum(), (fk & ~on & ~mov).sum()], float)
                    break
        return R
    M = (('kept3', 0, 1), ('fk', 2, 3), ('fk2', 4, 5), ('aw', 6, 7))
    for st in ('E', 'S'):
        print(f"\n### sim step {st}: arm vs c3m3 (pooled %, base/arm, diff [95% seq-bootstrap CI])")
        print('| set | arm | n | kept3 | fk | fk2 | AW/trk | base fk lost mov/still |\n|---|---|---|---|---|---|---|---|')
        J[st] = {}
        for arm in [a for a in SIMDIRS if a != 'c3m3']:
            for setname, doms in (('sim5', fin31.DOMS), ('long', ['long'])):
                B, A = {}, {}
                for dom in doms: B.update(sload('c3m3', st, dom)); A.update(sload(arm, st, dom))
                keys = [q for q in B if q in A]
                if not keys: continue
                b = np.array([B[q] for q in keys]); a = np.array([A[q] for q in keys]); n = len(keys)
                I = np.random.default_rng(0).integers(0, n, (4000, n)); cells = []; jj = {}
                for name, i0, i1 in M:
                    rb = 100 * b[:, i0].sum() / max(b[:, i1].sum(), 1); ra = 100 * a[:, i0].sum() / max(a[:, i1].sum(), 1)
                    dd = 100 * a[I, i0].sum(1) / np.maximum(a[I, i1].sum(1), 1) - 100 * b[I, i0].sum(1) / np.maximum(b[I, i1].sum(1), 1)
                    lo, hi = np.percentile(dd, [2.5, 97.5]); jj[name] = (rb, ra, ra - rb, lo, hi)
                    cells.append(f"{rb:.1f}/{ra:.1f} {ra - rb:+.2f} [{lo:+.2f},{hi:+.2f}]")
                print(f"| {setname} | {arm} | {n} | " + ' | '.join(cells) + f" | {int(b[:, 8].sum())}/{int(b[:, 9].sum())} |")
                J[st][f'{setname}_{arm}'] = jj
    json.dump(J, open(f'{N}/t36/res/fair36_sim.json', 'w'), indent=1, default=float)


if __name__ == '__main__':
    w = sys.argv[1] if len(sys.argv) > 1 else 'all'
    if w in ('twin', 'all'): twin()
    if w in ('sim', 'all'): sim()
