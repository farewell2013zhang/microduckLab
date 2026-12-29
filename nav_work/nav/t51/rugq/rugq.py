"""t51/rugq/rugq.py: outline make-up of strict bodies (s233 rug vs box): each outline pixel -> border / shared with the box truth / own;
is it a colour edge (tex within 2 px), and does it vote moving / still / cannot-tell under the body's own fitted motion (-16..16)."""
import sys, pickle
sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/t51'); sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/seg44')
import numpy as np, cv2
import ref46 as M, ref47 as Q, ref51 as R9, core51 as C, eval51 as E, render44 as R4, lk51 as LK
tag = 't42v_l_s233'; clip = M.Clip(tag); Z = clip.Z
S = E.truth_npz(tag) if hasattr(E, 'truth_npz') else dict(np.load(f'{M.N}/seg44/seg/{tag}.seg44.npz'))
D = pickle.load(open('/Users/samsung-pc/MicroduckLab/nav_work/nav/t51/out/diag_rug.pkl', 'rb'))
H, W = 320, 180
K3 = np.ones((3, 3), np.uint8); K5 = np.ones((5, 5), np.uint8); K9 = np.ones((9, 9), np.uint8)
frames = [int(a) for a in sys.argv[1:]] or [2340, 2344, 2352, 2355, 2357]
for f in frames:
    F = C.build_F(clip, f, None, store=False)
    tm = LK.truth_half(S, Z, f, R4).astype(bool)
    tex = F['tex']; tex2 = cv2.dilate(tex.astype(np.uint8), K5) > 0
    for bb in D['B'][f]:
        if not bb['strict']: continue
        body = np.unpackbits(bb['body'])[:H * W].reshape(H, W).astype(bool)
        inn = (body & (cv2.dilate(tm.astype(np.uint8), K9) > 0)).sum() / body.sum()
        who = 'BOX' if inn > 0.5 else 'RUG'
        outl = body & ~(cv2.erode(body.astype(np.uint8), K3) > 0)             # outline pixels (1 px)
        yy, xx = np.mgrid[:H, :W]; border = (yy < 4) | (yy >= H - 4) | (xx < 4) | (xx >= W - 4)
        other = cv2.dilate(tm.astype(np.uint8), K9) > 0 if who == 'RUG' else np.zeros_like(tm)
        if who == 'BOX':   # box outline shared with something else = next to non-box strict/region? use: next to truth boundary outside = own
            other = np.zeros_like(tm)
        cls = np.where(border, 0, np.where(other, 1, 2))
        f16 = Q.body_motion(F, body, -16, 16); js = Q.js_of(F, -16, 16)
        # vote on colour-edge pixels near the outline (band 2 px inside/outside the outline that are tex)
        band = (cv2.dilate(outl.astype(np.uint8), K5) > 0) & tex
        ys, xs, lr, inf = Q.pix_lr(F, band, js, f16['v'], f16['zoom'], f16['c'], f16['rad'])
        lab = np.full((H, W), -9, int); lab[ys, xs] = np.where(~inf, 0, np.where(lr > Q.P2['LR'], 1, np.where(lr < -Q.P2['LR'], -1, 0)))
        # nearest outline class for each band pixel
        _, near = cv2.distanceTransformWithLabels((~outl).astype(np.uint8), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
        oy, ox = np.nonzero(outl); idmap = np.zeros(near.max() + 1, int); 
        # map label -> outline class
        lbl_of_out = near[oy, ox]; idmap[lbl_of_out] = cls[oy, ox]
        bc = idmap[near[ys, xs]]
        # whole-body vote (what the test used): all tex pixels of the body
        ex_ = R9.owned_cont(F, body); nex = int((body & tex & ex_).sum())
        _, _, lrb, infb = Q.pix_lr(F, body & tex & ~ex_, js, f16['v'], f16['zoom'], f16['c'], f16['rad'])
        print(f"f{f} {who} area {body.sum()} in-truth {inn:.2f} motion v=({f16['v'][0]:.1f},{f16['v'][1]:.1f}) zoom {f16['zoom']:.2f} | test vote: moving {int((infb & (lrb > Q.P2['LR'])).sum())} still {int((infb & (lrb < -Q.P2['LR'])).sum())} cannot-tell {int((~infb | (np.abs(lrb) <= Q.P2['LR'])).sum())} (removed as owned by outside: {nex})")
        mvm = np.zeros((H, W), np.uint8); stm = np.zeros((H, W), np.uint8)
        yb, xb = np.nonzero(body & tex & ~ex_); sel_ = infb & (lrb > Q.P2['LR']); mvm[yb[sel_], xb[sel_]] = 1
        sel_ = infb & (lrb < -Q.P2['LR']); stm[yb[sel_], xb[sel_]] = 1
        mvc = cv2.dilate(mvm, K5)[oy, ox] > 0; stc = cv2.dilate(stm, K5)[oy, ox] > 0
        for c, nm in ((0, 'image border'), (1, 'shared with box'), (2, 'own')):
            q = cls[oy, ox] == c
            if q.sum(): print(f"   COVER {nm:16s} outline {int(q.sum()):4d} px: moving evidence within 2px {100*(mvc&q).sum()/q.sum():3.0f}%  still {100*(stc&~mvc&q).sum()/q.sum():3.0f}%  none {100*(~mvc&~stc&q).sum()/q.sum():3.0f}%")
        for c, nm in ((0, 'image border'), (1, 'shared with box'), (2, 'own')):
            n = int((cls[oy, ox] == c).sum())
            if n == 0: continue
            ce = int(((cls == c) & outl & tex2).sum())
            sel = bc == c; l = lab[ys[sel], xs[sel]]
            print(f"   {nm:16s} outline {n:4d} px ({100*n/len(oy):3.0f}%) colour-edge {100*ce/max(n,1):3.0f}% | edge px near it: moving {int((l==1).sum()):4d} still {int((l==-1).sum()):4d} cannot-tell {int((l==0).sum()):4d}")
    sys.stdout.flush()
