"""t30/fin30.py (= t29/fin29 + t30/sc first + stopped-target kept: kepts = kept on visible frames where the target has been still >= 3 s, recs with >= 15 such frames; not in the rule)
t24/fin23.py BASE ARM [ARM...]: per-recording vw / kept / kept3 / AW-per-tracked (12 tuning recs, TRUTH=v19), paired diff ARM-BASE,
better n/12 and recording-bootstrap 95% CI (4000 resamples, seed 0). kept3 (T23 metric fix, user rule) = kept-visible % excluding frames
where the target has been still (speed <= 0.1 m/s) for >= 3 s (45 frames), = t22/kept3.py. Files: t24/sc, t22/sc, t19/truth (first found)."""
import sys, os, json, numpy as np
N = '/Users/samsung-pc/MicroduckLab/nav_work/nav'; sys.path.insert(0, f'{N}/t18')
import m17
D = ('t30/sc', 't29/sc', 't28/sc', 't27/sc', 't26b/sc', 't26/sc', 't25/sc', 't24/sc', 't22/sc', 't19/truth')


def load(a):
    R = {}
    for t in m17.RECS:
        for d in D:
            f = f'{N}/{d}/frames_{t}_rp_{a}_v19.npz'
            if os.path.exists(f):
                R[t] = m17.stats(f, f'{N}/{d}/out/{t}.score_rp_{a}_v19_h.json')
                fz = np.load(f); vis, on = fz['vis'], fz['on']; n = len(vis)
                sp = np.load(f'{N}/t19/truth/{t}.truth19.npz')['speed'][:n]; ss = np.zeros(n); c = 0
                for i in range(n): c = c + 1 if sp[i] <= 0.1 else 0; ss[i] = c / 15
                m = vis & (ss < 3); R[t]['kept3'] = 100 * on[m].mean(); R[t]['keptf'] = 100 * on[vis].mean()
                ms = vis & (ss >= 3); R[t]['kepts'] = 100 * on[ms].mean() if ms.sum() >= 15 else float('nan'); R[t]['nst'] = int(ms.sum())
                break
    return R


def per(R, k):
    return {t: (100 * R[t]['vw'] / max(R[t]['tv'], 1) if k == 'vw' else 100 * R[t]['aw'] / max(R[t]['trk'], 1) if k == 'aw' else R[t][k]) for t in R}


if __name__ == '__main__':
    b = sys.argv[1]; B = load(b); rng = np.random.default_rng(0)
    print(m17.line(b, B) + f"  kept3 {np.mean(list(per(B, 'kept3').values())):5.1f}")
    for a in sys.argv[2:]:
        A = load(a); assert len(A) == 12 and len(B) == 12, (len(A), len(B))
        print(m17.line(a, A) + f"  kept3 {np.mean(list(per(A, 'kept3').values())):5.1f}")
        K = ('vw', 'kept', 'kept3', 'aw')
        P = {k: (per(B, k), per(A, k)) for k in K}
        print(f"{'rec':12s} " + '  '.join(f'{k}:{b}/{a}' for k in K))
        for t in B: print(f"{t:12s} " + '  '.join(f'{P[k][0][t]:5.1f}/{P[k][1][t]:5.1f}' for k in K))
        for k in K:
            d = np.array([P[k][1][t] - P[k][0][t] for t in B]); bs = [rng.choice(d, len(d)).mean() for _ in range(4000)]
            good = int(((d > 0) if k.startswith('kept') else (d < 0)).sum())
            print(f"RES {a}-{b} {k:5s} mean {d.mean():+.2f} [{np.percentile(bs,2.5):+.2f},{np.percentile(bs,97.5):+.2f}] better {good}/12")
        d = np.array([A[t]['kepts'] - B[t]['kepts'] for t in B]); d = d[~np.isnan(d)]
        print(f"KST {a}-{b} kepts base {np.nanmean([B[t]['kepts'] for t in B]):.1f} arm {np.nanmean([A[t]['kepts'] for t in B]):.1f} diff {d.mean():+.2f} recs {len(d)} frames {sum(B[t]['nst'] for t in B)}")
