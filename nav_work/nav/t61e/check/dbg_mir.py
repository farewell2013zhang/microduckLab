import sys, glob, pickle, numpy as np, cv2
sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/t61e')
import common61b as C, mir61e as MR, lk51 as LK
sys.path.insert(0, f'{C.N}/t59'); import sc59, truth59 as TR
tag, d = sys.argv[1], sys.argv[2]; fs = [int(x) for x in sys.argv[3:]]
clip = C.clip_of('sim', tag); TR.patch(C.M); S = TR.seg(tag)
R = {}
for fn in glob.glob(f'{d}/{tag}_*.pkl'):
    c = pickle.load(open(fn, 'rb')); R.update({f: [C.up(p) for oi, p in v] for f, v in c['frames'].items()})
for f in fs:
    tmh = LK.truth_half(S, clip.Z, f, C.R4); img = clip.img(f); L = MR._lab(img)
    d16 = cv2.dilate(tmh.astype(np.uint8), np.ones((17, 17), np.uint8)) > 0
    cand = [m for m in R[f] if (m & d16).sum() < 0.1 * m.sum()] + [b[3] for b in LK.leak_blobs(R[f], tmh)]
    for b in MR.comps(tmh):
        for m in cand:
            ys, xs = np.nonzero(m); tol = max(4, 0.5 * b['w']); cols = np.unique(xs)
            ring = (cv2.dilate(m.astype(np.uint8), np.ones((17, 17), np.uint8)) > 0) & ~(cv2.dilate(m.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0) & ~tmh
            cm, cr, cf = L[b['m']].mean(0), L[m].mean(0), L[ring].mean(0); dm = cm - cf; nd = np.linalg.norm(dm); dr = cr - cf; al = dr @ dm / nd ** 2
            print(f, 'mover', b['x0'], b['x1'], b['y0'], b['y1'], 'reg y', ys.min(), ys.max(), 'x', xs.min(), xs.max(), 'colfrac', round(((cols >= b['x0'] - tol) & (cols <= b['x1'] + tol)).mean(), 2),
                  'cm', cm.round(1), 'cr', cr.round(1), 'cf', cf.round(1), 'nd', round(nd, 1), 'al', round(al, 2), 'perp', round(float(np.linalg.norm(dr - al * dm)), 1), MR.ismirror(m, img, tmh))
