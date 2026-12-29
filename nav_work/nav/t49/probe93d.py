"""t49/probe93d.py tag f...: strict bodies (W2): body vote vs ring px moving WITH the body's motion (outside structure sharing the motion)"""
import sys
sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/t49'); sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/seg44')
import numpy as np, cv2, ref46 as M, ref47 as Q, ref49 as R9, core49 as C, eval49 as E, render44 as R4
E.apply(dict(X=dict(TRAJ2=1, TNONE=1, BIGZONE=1), X9=dict(TRAJ3=1, WINU=2, BORDER=1, SIZEK=0.07, OWN=2, JIT=8.0), CX=dict(CHAIN=3), PS=dict(LINKGAP2=8)))
C.SCACHE = '/Users/samsung-pc/MicroduckLab/nav_work/nav/t49/cache_s'
clip = M.Clip(sys.argv[1]); S = dict(np.load(f'{M.N}/seg44/seg/{clip.tag}.seg44.npz'))
for f in map(int, sys.argv[2:]):
    F = C.build_F(clip, f, None, False); tm = cv2.resize(R4.mask_of(S, f).astype(np.uint8), (M.W, M.H), interpolation=cv2.INTER_NEAREST) > 0
    bl, _, _ = R9.frame_bodies(F); js = Q.js_of(F, -16, 16)
    for x in bl:
        if not x['strict']: continue
        b = x['body']; ok, bf, ws, ex = R9.verify(F, b); f16 = [w for w in ws if w['win'] == (-16, 16)][0]
        rg = Q.ring_of(F, b); fr = Q.gfit(F, rg, js)
        wide = (cv2.dilate(b.astype(np.uint8), np.ones((41, 41), np.uint8)) > 0) & ~(cv2.dilate(b.astype(np.uint8), Q.K9) > 0) & F['tex']
        out = []
        for sel in (rg, wide):
            ys, xs = np.nonzero(sel); d = F['D'][js][:, ys, xs]; tau = F['tau'][js][:, None]
            gb = F['nx'][ys, xs] * f16['v'][0] + F['ny'][ys, xs] * f16['v'][1] + f16['zoom'] * (F['nx'][ys, xs] * (xs - f16['c'][0]) + F['ny'][ys, xs] * (ys - f16['c'][1])) / f16['rad']
            gr = F['nx'][ys, xs] * fr['v'][0] + F['ny'][ys, xs] * fr['v'][1] + fr['zoom'] * (F['nx'][ys, xs] * (xs - fr['c'][0]) + F['ny'][ys, xs] * (ys - fr['c'][1])) / fr['rad']
            cb, nv = R9._chi(F, js, ys, xs, d - gb[None] * tau); cr, _ = R9._chi(F, js, ys, xs, d - gr[None] * tau)
            sc = np.maximum(np.minimum(cb, cr) / np.maximum(nv - 2, 1), 1.0); lr = (cr - cb) / sc
            inf = (np.abs(gb - gr) * 16 >= 1) & (nv >= 4)
            out.append((int((inf & (lr > Q.P2['LR'])).sum()), int((inf & (lr < -Q.P2['LR'])).sum()), int(sel.sum())))
        print(f"f{f} area {x['area']} iou {Q.iou(b, tm):.2f} vote {x['vw']},{x['va']} ring(with,against,n) {out[0]} wide {out[1]}", flush=True)
