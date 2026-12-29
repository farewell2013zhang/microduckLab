"""t35/fin35.py = t34/fin34.py with arm rows from t35/sc (twin frames t35/sc first), long base c3m3 from t34/sc, out t35/res/j_ARM.json.
recording bootstrap of per-rec diffs), sim 5 held-out domains (base c3m3 t31/sc, arm t34/sc; E and S; sequence bootstrap of pooled ratios)
and the LONG domain (60 s sequences, t34/gen34.py; base c3m3 and arm both in t34/sc). Behaviour proxies (t31/fin31.proxies) twin + sim + long.
SIMARM '-' = twin only. Writes res/j_TWINARM.json and prints markdown."""
import sys, os, json, numpy as np
N = '/Users/samsung-pc/MicroduckLab/nav_work/nav'
sys.path.insert(0, f'{N}/t31'); sys.path.insert(0, f'{N}/t29'); sys.path.insert(0, f'{N}/t18'); sys.path.insert(0, f'{N}/t30'); sys.path.insert(0, f'{N}/t34')
import sim31, sim34, fin31, fin29, m17  # noqa
fin29.D = ('t35/sc', 't34/sc', 't31b/sc', 't30/sc') + tuple(fin29.D)
B31, A34, L34 = f'{N}/t31/sc', f'{N}/t35/sc', f'{N}/t34/sc'
TB = 'c3c'; SB = 'c3m3'


def sload(d, arm, st, dom):
    R = {}
    for q in sim31.seqs(dom):
        f = f"{d}/{q.replace('/', '__')}_{st}_{arm}.json"
        if os.path.exists(f): R[q] = json.load(open(f))
    return R


def twin(ta):
    B, A = fin29.load(TB), fin29.load(ta); assert len(A) == 12 and len(B) == 12, (ta, len(A))
    rng = np.random.default_rng(0); out = {}
    for k in ('kept3', 'kept', 'aw', 'vw'):
        pb, pa = fin29.per(B, k), fin29.per(A, k); d = np.array([pa[t] - pb[t] for t in B])
        bs = [rng.choice(d, len(d)).mean() for _ in range(4000)]
        good = int(((d > 0) if k.startswith('kept') else (d < 0)).sum())
        out[k] = dict(base=float(np.mean(list(pb.values()))), arm=float(np.mean(list(pa.values()))), d=float(d.mean()),
                      lo=float(np.percentile(bs, 2.5)), hi=float(np.percentile(bs, 97.5)), better=good)
    return out


def sproxy(d, arm, st, doms):
    P = []
    for dom in doms:
        for q in sim31.seqs(dom):
            f = f"{d}/{q.replace('/', '__')}_{st}_{arm}.npz"
            if os.path.exists(f): P.append(fin31.proxies(np.load(f), sim31.fps_of(q)))
    return P


if __name__ == '__main__':
    ta, sa = sys.argv[1], sys.argv[2]; J = {'twin': twin(ta), 'sim': {}, 'arm': ta, 'simarm': sa}
    t = J['twin']; f = lambda k: f"{t[k]['base']:.1f}/{t[k]['arm']:.1f} | {t[k]['d']:+5.2f} [{t[k]['lo']:+5.2f},{t[k]['hi']:+5.2f}] {t[k]['better']}/12"
    print(f"### {ta} vs c3m3 (twin 12 recs; per-rec mean, diff [95% CI] n better)")
    print('| | kept3 | kept | AW/trk | vw |\n|---|---|---|---|---|')
    print(f"| twin12 | {f('kept3')} | {f('kept')} | {f('aw')} | {f('vw')} |")
    if sa != '-':
        for st in ('E', 'S'):
            print(f"\n### sim {sa} vs c3m3, step {st} (cells: base/arm, diff [95% CI])")
            print('| domain | n | kept3 | d kept3 | kept | d kept | AW/trk | d AW/trk | vw | d vw | memW | kept3 seq +/- | ms/fr trk | flag |')
            print('|' + '---|' * 14)
            allk = []; BA = {}; AA = {}; J['sim'][st] = {}
            for dom in fin31.DOMS + ['long']:
                B = sload(B31 if dom != 'long' else L34, SB, st, dom); A = sload(A34, sa, st, dom); keys = [q for q in B if q in A]
                if not keys: print(f'| {dom} | missing |'); continue
                assert len(keys) == len(B), (sa, st, dom, len(keys), len(B))
                line, c = fin31.row(dom, B, A, keys); print(line); J['sim'][st][dom] = c
                if dom != 'long': allk += keys; BA.update(B); AA.update(A)
            line, c = fin31.row('ALL sim (5 dom)', BA, AA, allk); print(line); J['sim'][st]['ALL'] = c
    print(f"\n### behaviour proxies: tracking % | first lock s med/p90 (none) | first ON-target lock s med/p90 | relock s med/p90 (n, cens)")
    print('| set | arm | trk % | first lock | first on-target | relock |'); print('|---|---|---|---|---|---|')
    J['prox'] = {}
    for arm in (TB, ta):
        P = fin31.twin_proxies(arm); print(f'| twin12 | {arm} | {fin31.ptab(P)} |'); J['prox'][f'twin_{arm}'] = fin31.ptab(P)
    if sa != '-':
        for st in ('E', 'S'):
            for d, arm in ((B31, SB), (A34, sa)):
                P = sproxy(d, arm, st, fin31.DOMS); print(f'| sim5 {st} | {arm} | {fin31.ptab(P)} |'); J['prox'][f'sim{st}_{arm}'] = fin31.ptab(P)
            for d, arm in ((L34, SB), (A34, sa)):
                P = sproxy(d, arm, st, ['long']); print(f'| long {st} | {arm} | {fin31.ptab(P)} |'); J['prox'][f'long{st}_{arm}'] = fin31.ptab(P)
    json.dump(J, open(f'{N}/t35/res/j_{ta}.json', 'w'), indent=1, default=float)
