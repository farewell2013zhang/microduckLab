"""t49/probe93.py tag f...: free-edge evidence numbers per body (W2 base). shared = boundary tex px whose edge line continues outside."""
import sys
sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/t49'); sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/seg44')
import numpy as np, cv2, ref46 as M, ref47 as Q, ref49 as R9, core49 as C, eval49 as E, render44 as R4
E.apply(dict(X=dict(TRAJ2=1, TNONE=1, BIGZONE=1), X9=dict(TRAJ3=1, WINU=2, BORDER=1, SIZEK=0.07, OWN=2, JIT=8.0), CX=dict(CHAIN=3), PS=dict(LINKGAP2=8)))
C.SCACHE = '/Users/samsung-pc/MicroduckLab/nav_work/nav/t49/cache_s'
clip = M.Clip(sys.argv[1]); S = dict(np.load(f'{M.N}/seg44/seg/{clip.tag}.seg44.npz'))
def shared(F, body):
    tex = body & F['tex']
    inner = cv2.erode(body.astype(np.uint8), np.ones((2 * R9.X9['OWNB'] + 1,) * 2, np.uint8)) > 0
    yb, xb = np.nonzero(tex & ~inner)
    outz = (cv2.dilate(body.astype(np.uint8), np.ones((25, 25), np.uint8)) > 0) & ~body & F['tex']; yo, xo = np.nonzero(outz)
    m = np.zeros_like(body)
    if len(yb) == 0 or len(yo) < 3: return m
    nxb, nyb = F['nx'][yb, xb], F['ny'][yb, xb]; nxo, nyo = F['nx'][yo, xo], F['ny'][yo, xo]
    dx = xo[None] - xb[:, None]; dy = yo[None] - yb[:, None]
    par = np.abs(nxb[:, None] * nxo[None] + nyb[:, None] * nyo[None]) > 0.9
    near = (dx ** 2 + dy ** 2 <= 144) & (np.abs(nxb[:, None] * dx + nyb[:, None] * dy) <= 1.5) & par
    h = near.sum(1) >= 3; m[yb[h], xb[h]] = True; return m
for f in map(int, sys.argv[2:]):
    F = C.build_F(clip, f, None, False); tm = cv2.resize(R4.mask_of(S, f).astype(np.uint8), (M.W, M.H), interpolation=cv2.INTER_NEAREST) > 0
    bl, lab, edge = R9.frame_bodies(F); js = Q.js_of(F, -16, 16)
    for x in bl:
        b = x['body']; tex = b & F['tex']; sh = shared(F, b); ex = R9.owned_cont(F, b); fr = tex & ~sh & ~ex
        fb = Q.gfit(F, tex & ~ex, js); ff = Q.gfit(F, fr, js); rg = Q.ring_of(F, b); fg = Q.gfit(F, rg, js) if rg.sum() >= 15 else None
        def rel(f1):
            if f1 is None or fg is None: return None
            dv = np.array(f1['v'] + [f1['zoom']]) - np.array(fg['v'] + [fg['zoom']]); sp = max(abs(t) for t in F['tau'][js])
            return round(float(max(np.hypot(dv[0], dv[1]), abs(dv[2])) * sp), 2), round(f1['gse'], 2), round(f1['z'], 1)
        def vote(sel, f1):
            if f1 is None or sel.sum() == 0: return (0, 0)
            _, _, lr, inf = Q.pix_lr(F, sel, js, f1['v'], f1['zoom'], f1['c'], f1['rad'])
            return int((inf & (lr > Q.P2['LR'])).sum()), int((inf & (lr < -Q.P2['LR'])).sum())
        print(f"f{f} body {x['area']} iou {Q.iou(b, tm):.2f} strict {x['strict']} tex {tex.sum()} shared {sh.sum()} excl {ex.sum()} free {fr.sum()}"
              f" | all rel {rel(fb)} vote {vote(tex & ~ex, fb)} | free-px vote(body fit) {vote(fr, fb)} shared-px vote {vote(tex & sh & ~ex, fb)} | free fit rel {rel(ff)} vote {vote(fr, ff)}", flush=True)
