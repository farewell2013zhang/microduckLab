"""fov_geo_sum.py: combine fov_geo_s8/s9.npz; sub-grid minimum (parabola) per axis; cost of the alternative F values"""
import numpy as np, math
Z = [np.load(f'/Users/samsung-pc/MicroduckLab/nav_work/nav/fov/fov_geo_s{s}.npz') for s in (8, 9)]
FH, FV = Z[0]['FH'], Z[0]['FV']
for key in ('cost0', 'cost'):
    C = np.concatenate([z[key] for z in Z]); S = C.mean(0); nf = len(C)
    g = FH <= 520
    a, b = np.unravel_index(S[g].argmin(), S[g].shape)
    def para(xs, ys, k):
        k = int(np.clip(k, 1, len(xs) - 2)); p = np.polyfit(xs[k - 1:k + 2], ys[k - 1:k + 2], 2); return -p[1] / (2 * p[0])
    fh = para(FH[g], S[g][:, b], a); fv = para(FV, S[g][a, :], b)
    # bootstrap over frames
    rng = np.random.default_rng(0); bh, bv = [], []
    for _ in range(300):
        Sb = C[rng.integers(0, nf, nf)].mean(0)[g]; a2, b2 = np.unravel_index(Sb.argmin(), Sb.shape)
        bh.append(para(FH[g], Sb[:, b2], a2)); bv.append(para(FV, Sb[a2, :], b2))
    print(f'{key} ({nf} frames): F_h {fh:.1f} (boot sd {np.std(bh):.1f}) -> HFOV {2*math.degrees(math.atan(180/fh)):.2f} deg;'
          f'  F_v {fv:.1f} (sd {np.std(bv):.1f}) -> VFOV {2*math.degrees(math.atan(320/fv)):.2f} deg')
    iv = np.abs(FV - 430).argmin()
    for f in (430, 440, 560, 620, 680, 773):
        print(f'   mean chamfer at F_h {f}, F_v 430: {S[np.abs(FH - f).argmin(), iv]:.2f} px')
