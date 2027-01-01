import sys, pickle, numpy as np, cv2
sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/t79'); sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/t66')
import post79 as P, cov79 as CV, common61b as C
st, tag, pk = sys.argv[1:4]; A = pickle.load(open(pk, 'rb')); clip = C.clip_of(st, tag); kk = 5
for f in [int(x) for x in sys.argv[4:]]:
  for oi, p in A['frames'][f]:
    m = P.up(p); mh = P.half(m); Lg = P.hlab(clip, f); lab = CV.segment(Lg, P.boxof(mh, 0.3, 4))
    op = cv2.morphologyEx(mh.astype(np.uint8), cv2.MORPH_OPEN, np.ones((kk, kk), np.uint8)) > 0; thin = mh & ~op
    n_, cc_ = cv2.connectedComponents(thin.astype(np.uint8), connectivity=8)
    print(f, oi, 'mask', mh.sum(), 'thin', thin.sum())
    for i in range(1, n_):
        S = cc_ == i; ys, xs = np.nonzero(S); labs = np.unique(lab[S], return_counts=True)
        vv = []
        for k in (-8, -4, 4, 8):
            L1w = P.warp_in(clip, f, f + k); Hm, _ = CV.static_h(Lg, L1w, CV.dil(mh, 3), P.boxof(mh, 1.0, 16), k)
            vv.append(None if Hm is None else CV.static_region(Lg, L1w, Hm, S, mh & ~S))
        print('  piece', i, S.sum(), f'y{ys.min()}-{ys.max()} x{xs.min()}-{xs.max()}', 'labs', dict(zip(labs[0].tolist(), labs[1].tolist())), 'col', Lg[S].mean(0).round(), 'static(whole piece)', vv)
