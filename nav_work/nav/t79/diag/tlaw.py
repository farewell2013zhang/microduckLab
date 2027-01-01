import sys, pickle, numpy as np, cv2
sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/t79'); sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/t66')
import post79 as P, cov79 as CV, common61b as C
st, tag, pk = sys.argv[1:4]; A = pickle.load(open(pk, 'rb')); clip = C.clip_of(st, tag)
for f in [int(x) for x in sys.argv[4:]]:
    mh = P.half(np.any([P.up(p) for _, p in A['frames'][f]], 0)); Lg = P.hlab(clip, f); wide = P.boxof(mh, 1.0, 16)
    for k in (-8, -4, 4, 8):
        L1w = P.warp_in(clip, f, f + k); excl = CV.dil(mh, 3)
        a = np.clip(Lg[..., 0], 0, 255).astype(np.uint8); b = np.clip(L1w[..., 0], 0, 255).astype(np.uint8)
        fl = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM).calc(a, b, None)
        gm = cv2.magnitude(cv2.Sobel(Lg[..., 0], cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(Lg[..., 0], cv2.CV_32F, 0, 1, ksize=3)) / 8
        y0, y1, x0, x1 = wide; use = np.zeros(mh.shape, bool); use[y0:y1, x0:x1] = True; use &= ~excl & (gm >= 2.0)
        yy, xx = np.nonzero(use); src = np.stack([xx, yy], 1).astype(np.float32); dst = src + fl[yy, xx]
        Hm, inl = cv2.findHomography(src, dst, cv2.RANSAC, float(1 + 0.1 * abs(k)))
        qx, qy = CV.hmap(Hm, yy, xx); r = dst - np.stack([qx, qy], 1); rn = np.hypot(r[:, 0], r[:, 1])
        Hh, e = CV.static_law(Lg, L1w, excl, wide, k)
        print(f, k, 'shape', Lg.shape, 'npx', len(yy), 'inl', round(float(inl.mean()), 2), 'flow med', np.round(np.median(fl[yy, xx], 0), 2), 'res>0.8', int((rn >= 0.8).sum()), 'res p90', round(float(np.percentile(rn, 90)), 2), 'einl', CV._LAST.get('einl'), CV._LAST.get('npar'), 'e', None if e is None else np.round(e[:2] / (e[2] if abs(e[2]) > 1e-6 else 1), 1))
