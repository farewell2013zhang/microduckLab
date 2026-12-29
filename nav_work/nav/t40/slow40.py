"""t40/slow40.py: AW/trk on frames where the camera turns slowly (user 2026-12-17: fast turns are hard anyway).
Turn rate = truth camera rotation (t19/res/rs_TAG Rt_cv), deg/s, 5-frame mean (as t37). Pooled over 12 recordings."""
import sys, json, numpy as np
sys.argv = [sys.argv[0]]; sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/t40')
import fit40 as G
N = G.N; M = json.load(open(f'{N}/t40/res/model_L.json'))
def rate(tag, n):
    R = np.load(f'{N}/t19/res/rs_{tag}.npz')['Rt_cv'][:n]; t = np.load(f'{N}/t19/truth/{tag}.truth19.npz')['sim_t'][:n]
    a = np.zeros(n)
    for i in range(1, n): a[i] = np.degrees(np.arccos(np.clip((np.trace(R[i].T @ R[i - 1]) - 1) / 2, -1, 1)))
    r = a / np.maximum(np.r_[1 / 15, np.diff(t)], 1e-3); return np.convolve(r, np.ones(5) / 5, 'same')
for s in ('new', 'old'):
    SS = [G.load(t) for t in G.tags(s)]; RT = [rate(S['tag'], len(S['trk'])) for S in SS]
    print(f'== twin {s} 12')
    for lab, thr in (('c3m3', None), ('BSCORE 0.40', 0.40), ('BSCORE 0.45', 0.45)):
        reps = [S['trk'].copy() if thr is None else G.gate(S, G.predict(M, S['x']), thr)[0] for S in SS]
        out = []
        for X in (1e9, 60, 30):
            T = W = Tb = Wb = 0; fast = 0
            for S, r, rep in zip(SS, RT, reps):
                trk = S['trk'] & rep; on = S['on'] & rep; m = r < X
                T += (trk & m).sum(); W += (trk & ~on & m).sum()
                # also drop locks born during a fast turn (rate at first reported frame >= X)
                keep = np.ones(len(trk), bool)
                for l, f in S['locks'].items():
                    fr = f[rep[f]]
                    if len(fr) and r[fr[0]] >= X: keep[f] = False
                Tb += (trk & m & keep).sum(); Wb += (trk & ~on & m & keep).sum()
            out.append(f'turn<{X if X < 1e8 else "all"}: AW {100*W/T:.1f}% of {T} | +no fast-born locks {100*Wb/max(Tb,1):.1f}% of {Tb}')
        print(f'{lab:12s} ' + ' || '.join(out))
    allT = sum(S['trk'].sum() for S in SS); allF = sum(((r >= 60) & S['trk']).sum() for S, r in zip(SS, RT)); allN = sum(len(r) for r in RT)
    print(f'tracked frames with turn>=60: {100*allF/allT:.1f}%; all frames turn>=60: {100*sum((r>=60).sum() for r in RT)/allN:.1f}%, >=30: {100*sum((r>=30).sum() for r in RT)/allN:.1f}%')
