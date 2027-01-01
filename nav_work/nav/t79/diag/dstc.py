"""diag: why STC did not remove a region. args: ST TAG HOLDPKL frames..."""
import sys, pickle, numpy as np, cv2
sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/t79'); sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/t66')
import post79 as P, cov79 as CV, common61b as C
st, tag, pk = sys.argv[1:4]; fs = [int(x) for x in sys.argv[4:]]
A = pickle.load(open(pk, 'rb')); clip = C.clip_of(st, tag)
for f in fs:
    v = A['frames'][f]
    for j, (oi, p) in enumerate(v):
        m = P.up(p); mh = P.half(m); Lg = P.hlab(clip, f); box = P.boxof(mh, 0.3, 4); lab = CV.segment(Lg, box)
        edge = mh & ~(cv2.erode(mh.astype(np.uint8), P.k3, borderType=cv2.BORDER_CONSTANT, borderValue=0) > 0)
        print(f'f{f} obj{oi} mask {mh.sum()} px half, regions in mask:')
        for r in np.unique(lab[mh]):
            R_ = lab == r; S = R_ & mh
            ys, xs = np.nonzero(S); body = mh & ~S
            dc = np.linalg.norm(Lg[S].mean(0) - Lg[body].mean(0)) if body.any() else 0
            print(f'  r{r}: in {S.sum()} of {R_.sum()} ({S.sum()/R_.sum():.2f}) frac_mask {S.sum()/mh.sum():.2f} edge {bool((S&edge).any())} col {Lg[S].mean(0).round(0)} dcol {dc:.1f} bbox y{ys.min()}-{ys.max()} x{xs.min()}-{xs.max()}')
        ex = np.zeros_like(mh); wide = P.boxof(mh, 1.0, 16)
        for k in (-8, -4, 4, 8):
            L1w = P.warp_in(clip, f, f + k); Hm, hi = CV.static_h(Lg, L1w, CV.dil(mh, 3), wide, k)
            print('   lag', k, 'H', hi)
            if Hm is None: continue
            for r in np.unique(lab[mh]):
                S = (lab == r) & mh
                if S.sum() < 8 or S.sum() > 0.5 * mh.sum(): continue
                print('     r', r, CV.static_region(Lg, L1w, Hm, S, mh & ~S))
        cv2.imwrite(f'/Users/samsung-pc/MicroduckLab/nav_work/nav/t79/diag/seg_{tag}_{f}_{j}.png', np.concatenate([cv2.cvtColor(np.clip(Lg,0,255).astype(np.uint8), cv2.COLOR_LAB2BGR), cv2.applyColorMap(((lab*37)%255).astype(np.uint8), cv2.COLORMAP_JET) * mh[..., None]], 1))
