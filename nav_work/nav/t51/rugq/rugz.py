"""t51/rugq/rugz.py: how the carried rug outline grows backward: per frame, track area, colour zones it is made of, share of each zone inside."""
import sys, pickle
sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/t51'); sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/seg44')
import numpy as np, cv2
import ref46 as M, ref47 as Q, ref51 as R9, core51 as C, seg51 as SG, eval51 as E, render44 as R4, lk51 as LK
tag = 't42v_l_s233'; clip = M.Clip(tag); Z = clip.Z; H, W = 320, 180
S = E.truth_npz(tag) if hasattr(E, 'truth_npz') else dict(np.load(f'{M.N}/seg44/seg/{tag}.seg44.npz'))
D = pickle.load(open('/Users/samsung-pc/MicroduckLab/nav_work/nav/t51/out/diag_rug.pkl', 'rb')); tr = D['res'][0]['track']
K9 = np.ones((9, 9), np.uint8)
for f in [2357, 2352, 2348, 2344, 2340, 2335, 2330, 2320, 2310, 2304]:
    m = np.unpackbits(tr[f])[:H * W].reshape(H, W).astype(bool)
    img = clip.img(f); F = C.build_F(clip, f, None, store=False); lab, edge = Q.zones(F)
    tm = LK.truth_half(S, Z, f, R4).astype(bool)
    zs = [(z, int((lab == z).sum()), (m & (lab == z)).sum() / (lab == z).sum()) for z in np.unique(lab[m]) if z]
    zs = sorted(zs, key=lambda t: -t[1])
    rgb = Q.mean_lab(img, m)
    print(f, f"track {m.sum()} px, in box {(m & (cv2.dilate(tm.astype(np.uint8), K9) > 0)).sum() / m.sum():.2f}, box truth {tm.sum()} px, Lab {np.round(rgb).astype(int).tolist()}, zones {len(zs)}:",
          ' '.join(f"[{a}px {100*s:.0f}%in]" for z, a, s in zs[:5]))
    sys.stdout.flush()
