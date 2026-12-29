"""t49/probe93b.py tag f...: strict per body under OWN=2 vs OWN=3 with OWNA in (0,4,8,16) (W2 base)"""
import sys
sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/t49'); sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/seg44')
import numpy as np, cv2, ref46 as M, ref47 as Q, ref49 as R9, core49 as C, eval49 as E, render44 as R4
E.apply(dict(X=dict(TRAJ2=1, TNONE=1, BIGZONE=1), X9=dict(TRAJ3=1, WINU=2, BORDER=1, SIZEK=0.07, OWN=2, JIT=8.0), CX=dict(CHAIN=3), PS=dict(LINKGAP2=8)))
C.SCACHE = '/Users/samsung-pc/MicroduckLab/nav_work/nav/t49/cache_s'
clip = M.Clip(sys.argv[1]); S = dict(np.load(f'{M.N}/seg44/seg/{clip.tag}.seg44.npz'))
for f in map(int, sys.argv[2:]):
    F = C.build_F(clip, f, None, False); tm = cv2.resize(R4.mask_of(S, f).astype(np.uint8), (M.W, M.H), interpolation=cv2.INTER_NEAREST) > 0
    row = {}
    for own, a in [(2, 0), (4, 0)]:
        R9.X9['OWN'] = own; R9.X9['OWNA'] = float(a)
        bl, _, _ = R9.frame_bodies(F)
        for x in bl:
            k = (x['area'] // 20); ac = int(R9.owned_cont(F, x["body"]).sum()); vw = (x["vw"], x["va"])
            row.setdefault(k, [x['area'], round(Q.iou(x['body'], tm), 2)]).append(str(own) + ':' + ('S' if x['strict'] else '-') + str(ac) + str(vw))
    for k, v in row.items(): print('f', f, *v, flush=True)
