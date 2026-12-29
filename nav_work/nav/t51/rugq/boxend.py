"""t51/rugq/boxend.py: why the near box has no strict body at s233 2343-2357: every body that lies on the box, with its test results."""
import sys, pickle
sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/t51'); sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/seg44')
import numpy as np, cv2
import ref46 as M, ref47 as Q, eval51 as E, render44 as R4, lk51 as LK
tag = 't42v_l_s233'; clip = M.Clip(tag); Z = clip.Z; H, W = 320, 180
S = E.truth_npz(tag) if hasattr(E, 'truth_npz') else dict(np.load(f'{M.N}/seg44/seg/{tag}.seg44.npz'))
D = pickle.load(open('/Users/samsung-pc/MicroduckLab/nav_work/nav/t51/out/diag_rug.pkl', 'rb'))
K9 = np.ones((9, 9), np.uint8)
for f in range(int(sys.argv[1]), int(sys.argv[2]) + 1):
    tm = LK.truth_half(S, Z, f, R4).astype(bool); d9 = cv2.dilate(tm.astype(np.uint8), K9) > 0
    yy, xx = np.nonzero(tm)
    print(f, f"box truth {tm.sum()} px, bbox y{yy.min()}-{yy.max()} x{xx.min()}-{xx.max()}, bodies {len(D['B'][f])}")
    for bb in D['B'][f]:
        body = np.unpackbits(bb['body'])[:H * W].reshape(H, W).astype(bool)
        inn = (body & d9).sum() / max(body.sum(), 1); cov = (body & tm).sum() / tm.sum()
        if inn < 0.5: continue
        m = bb.get('m50') or {}
        print(f"   body a{bb['area']} in{inn:.2f} covers{cov:.2f} kind {bb['kind']} ok {bb['ok']} strict {bb['strict']} vote w{bb['vw']} a{bb['va']} z{bb['z']:.1f} tests {bb['tests']} why {m.get('why')}")
