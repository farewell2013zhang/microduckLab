"""t49/probe49.py tag f [f ...]: numbers of every body on frame f (variant V6 base): windows, trajectory, ring, per-pixel rhythm gain."""
import sys
sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/t49'); sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/seg44')
import numpy as np, cv2
import ref46 as M, ref47 as Q, ref49 as R9, core49 as C, eval49 as E, render44 as R4
E.apply(dict(X=dict(TRAJ2=1, TNONE=1, BIGZONE=1), X9=dict(TRAJ3=1, WINU=2, BORDER=1, SIZEK=0.07, OWN=1), CX=dict(CHAIN=3), PS=dict()))
C.SCACHE = '/Users/samsung-pc/MicroduckLab/nav_work/nav/t49/cache_s'
clip = M.Clip(sys.argv[1]); S = dict(np.load(f'{M.N}/seg44/seg/{clip.tag}.seg44.npz'))
def gain(F, sel, js):
    ys, xs = np.nonzero(sel); d = F['D'][js][:, ys, xs]; s_ = F['S'][js][:, ys, xs]; V = F['V'][js][:, ys, xs]
    b = (V * d * s_).sum(0) / ((V * s_ * s_).sum(0) + 1e-6); ex = 1 - ((V * (d - b * s_) ** 2).sum()) / max((V * d * d).sum(), 1e-9)
    return float(np.median(np.abs(b))), float(ex), float(np.median(np.abs(s_[V]))) if V.any() else 0
for f in map(int, sys.argv[2:]):
    F = C.build_F(clip, f, None, False); tm = cv2.resize(R4.mask_of(S, f).astype(np.uint8), (M.W, M.H), interpolation=cv2.INTER_NEAREST) > 0
    bl, lab, edge = R9.frame_bodies(F); js = Q.js_of(F, -30, 30)
    for x in bl:
        ok, bf, ws, ex = R9.verify(F, x['body']); rg = Q.ring_of(F, x['body'])
        print(f"f{f} body {x['area']} iou {Q.iou(x['body'], tm):.2f} strict {x['strict']} tex {(x['body'] & F['tex']).sum()} ring {rg.sum()} gain body/ring {gain(F, x['body'] & F['tex'], js)} / {gain(F, rg, js)}")
        for w in ws: print(f"   win {w['win']} g {w['g']:.1f} gse {w['gse']:.2f} z {w['z']:.1f} grel {w['grel']:.1f} agree {w['agree']:.2f} dirr {w['dirr']:.2f} ok {w['ok']}")
        print('   traj', {k: (round(v, 2) if isinstance(v, float) else v) for k, v in (ex['traj'] or {}).items()}, 'vote', ex['vote'])
