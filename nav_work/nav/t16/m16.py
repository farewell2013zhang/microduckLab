"""t16/m16.py: design 055 T16 metric - wrong-lock frames incl. target NOT visible (background locks), next to visible-wrong / kept.
off  DIR BASE VAR...      : 12 tuning recordings (t9b/t9f1/t9f2/t9f12 x 37/39/42), frames DIR/frames_{rec}_rp_{v}_v.npz, kept from
                            DIR/out/{rec}.score_rp_{v}_v_h.json. DIR = t14 or t16 (variant names may be 'dir/var').
live DIR BASE,ARM SEEDS   : online runs DIR/frames_{arm}_l_s{seed}_live_v.npz, kept DIR/runs/{tag}.score_live_v_h.json; seed bootstrap.
Columns: vw% = wrong tracked frames while target visible / tracked-visible frames (pooled); kept = mean per recording/seed
(kept-visible %); AW = all wrong-lock frames (tracked and not on target, target visible or not); AW/trk = AW share of tracked
frames (pooled); inv = wrong-lock frames while the target is not visible; trk% = tracked frames / all frames."""
import sys, json, numpy as np
N = '/Users/samsung-pc/MicroduckLab/nav_work/nav'
RECS = [f'{a}_l_s{s}' for a in ('t9b', 't9f1', 't9f2', 't9f12') for s in (37, 39, 42)]


def stats(npz, sc):
    Z = np.load(npz); trk, on, vis = Z['trk'], Z['on'], Z['vis']
    kept = json.load(open(sc))['h']['kept_vis_pct']
    return dict(n=len(trk), trk=int(trk.sum()), tv=int((trk & vis).sum()), vw=int((trk & vis & ~on).sum()),
                aw=int((trk & ~on).sum()), inv=int((trk & ~vis).sum()), kept=kept)


def pool(R):
    s = lambda k: sum(r[k] for r in R.values())
    return dict(vw=100 * s('vw') / max(s('tv'), 1), kept=float(np.mean([r['kept'] for r in R.values()])), aw=s('aw'),
                awt=100 * s('aw') / max(s('trk'), 1), inv=s('inv'), trkp=100 * s('trk') / max(s('n'), 1), n=len(R))


def line(name, R):
    p = pool(R)
    return f"{name:14s} n={p['n']:2d} vw {p['vw']:5.1f}%  kept {p['kept']:5.1f}  AW {p['aw']:6d} ({p['awt']:5.1f}% of trk)  inv-wrong {p['inv']:6d}  trk {p['trkp']:5.1f}%"


def per(R, k):
    r = R
    return {t: (100 * r[t]['vw'] / max(r[t]['tv'], 1) if k == 'vw' else r[t]['kept'] if k == 'kept' else 100 * r[t]['aw'] / max(r[t]['trk'], 1)) for t in r}


def cmp(A, B, nb, nv):
    com = [t for t in A if t in B]
    out = []
    for k in ('vw', 'kept', 'awt'):
        a, b = per(A, k if k != 'awt' else 'aw'), per(B, k if k != 'awt' else 'aw')
        d = [b[t] - a[t] for t in com]; good = sum((x > 0) if k == 'kept' else (x < 0) for x in d)
        out.append(f"{k} {np.mean(d):+.1f} better {good}/{len(com)}")
    return f"  {nv} - {nb}: " + ', '.join(out)


def boot(A, B, S):
    rng = np.random.default_rng(0); I = rng.integers(0, len(S), (10000, len(S)))
    res = []
    for k, num, den in (('vw', 'vw', 'tv'), ('AW/trk', 'aw', 'trk')):
        a = {x: np.array([A[s][x] for s in S]) for x in (num, den)}; b = {x: np.array([B[s][x] for s in S]) for x in (num, den)}
        d = 100 * b[num][I].sum(1) / np.maximum(b[den][I].sum(1), 1) - 100 * a[num][I].sum(1) / np.maximum(a[den][I].sum(1), 1)
        d0 = 100 * b[num].sum() / b[den].sum() - 100 * a[num].sum() / a[den].sum()
        res.append(f"{k} {d0:+.1f} CI {np.percentile(d,2.5):+.1f}..{np.percentile(d,97.5):+.1f} P<0 {np.mean(d<0):.2f}")
    ka, kb = np.array([A[s]['kept'] for s in S]), np.array([B[s]['kept'] for s in S])
    d = (kb[I] - ka[I]).mean(1)
    res.append(f"kept {np.mean(kb-ka):+.1f} CI {np.percentile(d,2.5):+.1f}..{np.percentile(d,97.5):+.1f} better {int((kb>ka).sum())}/{len(S)}")
    return '  boot: ' + '; '.join(res)


if __name__ == '__main__':
    mode = sys.argv[1]
    if mode == 'off':
        D = sys.argv[2]; V = sys.argv[3:]; A = {}
        for v in V:
            d, vv = (v.split('/') if '/' in v else (D, v))
            R = {}
            for t in RECS:
                try: R[t] = stats(f'{N}/{d}/frames_{t}_rp_{vv}_v.npz', f'{N}/{d}/out/{t}.score_rp_{vv}_v_h.json')
                except FileNotFoundError: pass
            A[v] = R; print(line(v, R))
        for v in V[1:]: print(cmp(A[V[0]], A[v], V[0], v))
    else:
        D = sys.argv[2]; arms = sys.argv[3].split(','); S = [int(x) for x in sys.argv[4].split(',')]; A = {}
        for a in arms:
            R = {}
            for s in S:
                tag = f'{a}_l_s{s}'
                try: R[s] = stats(f'{N}/{D}/frames_{tag}_live_v.npz', f'{N}/{D}/runs/{tag}.score_live_v_h.json')
                except FileNotFoundError: pass
            A[a] = R; print(line(a, R))
            print('   per seed AW/trk ' + ' '.join(f"{100*r['aw']/max(r['trk'],1):.0f}" for r in R.values()) + '  inv ' + ' '.join(str(r['inv']) for r in R.values()))
        for a in arms[1:]:
            com = [s for s in S if s in A[a] and s in A[arms[0]]]
            print(cmp(A[arms[0]], A[a], arms[0], a)); print(boot(A[arms[0]], A[a], com))
