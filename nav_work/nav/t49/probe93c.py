import sys
sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/t49'); sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/seg44')
import numpy as np, cv2, ref46 as M, ref47 as Q, ref49 as R9, core49 as C, eval49 as E, render44 as R4
E.apply(dict(X=dict(TRAJ2=1, TNONE=1, BIGZONE=1), X9=dict(TRAJ3=1, WINU=2, BORDER=1, SIZEK=0.07, OWN=2, JIT=8.0), CX=dict(CHAIN=3), PS=dict(LINKGAP2=8)))
C.SCACHE = '/Users/samsung-pc/MicroduckLab/nav_work/nav/t49/cache_s'
clip = M.Clip(sys.argv[1]); S = dict(np.load(f'{M.N}/seg44/seg/{clip.tag}.seg44.npz'))
for R9.X9['SIDER'] in (0, 1):
  for sr in (0, 1):
    R9.X9['SIDER'] = sr
    for f in map(int, sys.argv[2:]):
        F = C.build_F(clip, f, None, False); tm = cv2.resize(R4.mask_of(S, f).astype(np.uint8), (M.W, M.H), interpolation=cv2.INTER_NEAREST) > 0
        bl, _, _ = R9.frame_bodies(F)
        for x in bl:
            if not x['strict']: continue
            ok, bf, ws, ex = R9.verify(F, x['body']); fm = [w for w in ws if w['win'] == (-16, 16)]
            print('f', f, x['area'], round(Q.iou(x['body'], tm), 2), 'sider', sr, 'side', R9.side_test(F, x['body'], fm[0] if fm else None), flush=True)
