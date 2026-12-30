"""t67/dbg_flow.py SET TAG TD K F0 F1: lag-1 crop flow (DeformHold.flow) on the TRUTH mask of animal K vs the truth centroid shift (rotation
compensated) - checks the flow support mechanics (dev clips)."""
import sys, os
os.environ.setdefault('HP', 'SHO=1,DH=1')
sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/t67')
import hold67 as HH, numpy as np, cv2
C = HH.C; st, tag, TD, K, f0, f1 = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]), int(sys.argv[5]), int(sys.argv[6])
clip = C.clip_of(st, tag); Hd = HH.Holder(clip)
def tm(f):
    cl = cv2.imread(f'{TD}/truth/{tag}/{f:06d}.png', cv2.IMREAD_UNCHANGED); return cv2.resize((cl == 10 + K).astype(np.uint8), (C.W, C.H), interpolation=cv2.INTER_NEAREST) > 0
m0 = tm(f0); CM = HH.ColourModel(Hd, f0, m0); D = HH.DeformHold(Hd, f0, m0, CM, HH.mean_lab(Hd.lab(f0), m0))
print('cm', CM.sepo, CM.sepb)
for f in range(f0, f1):
    m, mg = tm(f), tm(f + 1)
    if m.sum() < 10 or mg.sum() < 10: continue
    w = C.warp(clip, m, f, f + 1); ys, xs = np.nonzero(w); y2, x2 = np.nonzero(mg); tr = (x2.mean() - xs.mean(), y2.mean() - ys.mean())
    fz = D.flow(f, f + 1, m, np.zeros(2))
    r = D.step(f, f + 1, m, np.array(tr), {f: np.zeros(2)}, 16.0, 2)
    iou = (r['mask'] & mg).sum() / max((r['mask'] | mg).sum(), 1) if 'mask' in r else None
    print(f, 'px', int(m.sum()), 'true %+.1f %+.1f' % tr, 'flow', None if fz is None else ('%+.1f %+.1f sp %.1f v %.2f' % (fz[0][0], fz[0][1], fz[1], fz[2])), '| step', r.get('why', r.get('src')), r.get('parts'), 'iou', iou)
