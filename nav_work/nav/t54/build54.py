"""t54/build54.py TAG A B STRIDE SAMPLES_TXT: build the static depth memory (mem54) over frames A..B (update every STRIDE frames) and, at
every sample frame (SAMPLES_TXT; F computed if it is not an update frame), store the prior and the tolerance comparison:
  out/TAG_A_B.samp.npz: frames, lo, hi, rc, edge, tex (sel px), tolN (T53n: con53 neighbour-allowed free gain), tolM (memory interval where
  known, else as T53n), conN / conM (con53 contradiction flag with T53n's gain / with the memory-constrained gain), oby (obs mask)
  tolerance = half width of the displacement interval accepted as static (union over the allowed gains of model +- max(3 tau, DMIN)),
  median over the pixel's valid lags (half px).
  out/TAG_A_B.stats.jsonl: memory stats per update."""
import sys, os, json, time
sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/t54')
import numpy as np, mem54 as MM
H, W = MM.H, MM.W; G = MM.grid()


def tol_of(CC, a, b):
    S, Tz, Vp = CC['S'], CC['Tz'], CC['Vp']; ends = []
    for g in (a, b):
        den = 1.0 + g[None] * Tz[:, None]; mdl = np.where(den > 0.05, g[None] * S / np.maximum(den, 0.05), 1e4)
        t3 = np.maximum(MM.MP['ZC'] * np.sqrt(CC['base2'] + (MM.MP['KAP'] * mdl) ** 2), MM.MP['DMIN']); ends += [mdl - t3, mdl + t3]
    lo = np.minimum(ends[0], ends[2]); hi = np.maximum(ends[1], ends[3]); hw = np.where(Vp, (hi - lo) / 2, np.nan)
    return np.nanmedian(hw, 0)


def constrained_rho(CC, a, b):
    allow = (G[:, None] >= a[None] - 1e-6) & (G[:, None] <= b[None] + 1e-6)
    snap = ~allow.any(0)   # interval narrower than the grid step: nearest grid value to its centre
    Cd = np.where(allow, CC['C'], np.inf); gi = np.argmin(Cd, 0)
    gi = np.where(snap, np.argmin(np.abs(G[:, None] - (0.5 * (a + b))[None]), 0), gi)
    return G[gi]


def sample(mem, clip, r, F, CC, CR):
    """T53n: detector F (rotation-residual corrected D), free gain in the neighbour range. Memory: known px tested on D0 (no image
    rotation fit, sensor rotation error in tau) with the stored interval; unknown px fall back to T53n (CC and CR share the px set)."""
    P = mem.render(r); ys, xs = CC['ys'], CC['xs']; assert (CR['ys'] == ys).all() and (CR['xs'] == xs).all()
    kn = P['known'][ys, xs]; ml = np.nan_to_num(P['lo'][ys, xs]); mh = np.nan_to_num(P['hi'][ys, xs])
    tolN = tol_of(CC, CC['nlo'], CC['nhi']); tolK = tol_of(CR, ml, mh); tolM = np.where(kn, tolK, tolN)
    rN = constrained_rho(CC, CC['nlo'], CC['nhi']); rK = constrained_rho(CR, ml, mh)
    conN = MM.residual_flags(CC, rN); conM = np.where(kn, MM.residual_flags(CR, rK), conN)
    im = lambda v, f=np.nan, dt=np.float16: (lambda z: (z.__setitem__((ys, xs), v), z)[1])(np.full((H, W), f, dt))
    return dict(lo=P['lo'].astype(np.float16), hi=P['hi'].astype(np.float16), rc=P['rc'].astype(np.float16), edge=P['edge'],
                tex=im(True, False, bool), tolN=im(tolN), tolM=im(tolM), conN=im(conN, False, bool), conM=im(conM, False, bool))


def main():
    tag, A, B, ST, sf = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), sys.argv[5]
    samp = sorted(set(int(x) for x in open(sf).read().split()) & set(range(A, B + 1)))
    out = f'/Users/samsung-pc/MicroduckLab/nav_work/nav/t54/out/{tag}_{A}_{B}'
    clip = MM.M.Clip(tag); mem = MM.Memory(clip); upd = set(range(A, B + 1, ST)); todo = sorted(upd | set(samp))
    S = {k: [] for k in ('lo', 'hi', 'rc', 'edge', 'tex', 'tolN', 'tolM', 'conN', 'conM', 'oby')}; fr = []
    fs = open(out + '.stats.jsonl', 'w'); t0 = time.time(); pok = clip.Z.get('pok')
    for i, r in enumerate(todo):
        try: F = MM.build_F(clip, r)
        except Exception as ex: print('F fail', r, ex, flush=True); continue
        CC = MM.cost(clip, F); CR = MM.cost(clip, F, raw=True); ob = MM.observe(clip, F, CR)
        if r in samp:
            d = sample(mem, clip, r, F, CC, CR); o = np.zeros((H, W), bool); o[ob['ys'], ob['xs']] = True; d['oby'] = o
            for k in S: S[k].append(d[k])
            fr.append(r)
        if r in upd:
            st = mem.update(r, ob); st['r'] = r; st['t'] = round(float(clip.T[r]), 3); fs.write(json.dumps(st) + '\n')
        if i % 200 == 0:
            print(f'{tag} {r} ({i}/{len(todo)}) {time.time() - t0:.0f}s pts {len(mem.n)} conf {int(mem.conf().sum())}', flush=True)
    fs.close()
    np.savez_compressed(out + '.samp.npz', frames=np.array(fr), **{k: np.array(v) for k, v in S.items()})
    print(f'DONE {tag} {A}-{B} {len(todo)} frames {time.time() - t0:.0f}s ({1000 * (time.time() - t0) / max(len(todo), 1):.0f} ms/frame)', flush=True)


if __name__ == '__main__':
    main()
