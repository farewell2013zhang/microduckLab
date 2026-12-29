"""t49/ownviz49.py tag f: draw each body of frame f: body tint, textured body px (yellow), px excluded by OWN (magenta), ring (cyan)."""
import sys
sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/t49'); sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/seg44')
import numpy as np, cv2, ref46 as M, ref47 as Q, ref49 as R9, core49 as C, eval49 as E
E.apply(dict(X=dict(TRAJ2=1, TNONE=1, BIGZONE=1), X9=dict(TRAJ3=1, WINU=2, BORDER=1, SIZEK=0.07, OWN=2, OWNM=float(sys.argv[3]), OWNR=float(sys.argv[4])), CX=dict(CHAIN=3), PS=dict()))
C.SCACHE = '/Users/samsung-pc/MicroduckLab/nav_work/nav/t49/cache_s'
clip = M.Clip(sys.argv[1]); f = int(sys.argv[2]); F = C.build_F(clip, f, None, False)
bl, _, _ = R9.frame_bodies(F); im = clip.img(f); im = cv2.resize(im, (M.W, M.H)) if im.shape[0] != M.H else im; pans = [im]
for x in bl[:4]:
    b = x['body']; ex = R9.owned_cont(F, b); p = im.copy(); p[b] = (0.6 * p[b] + (0, 0, 100)).astype(np.uint8)
    p[Q.ring_of(F, b)] = (255, 255, 0); p[b & F['tex']] = (0, 255, 255); p[ex] = (255, 0, 255); pans.append(p)
    print('body', x['area'], 'strict', x['strict'], 'tex', int((b & F['tex']).sum()), 'excluded', int(ex.sum()))
fn = f'/Users/samsung-pc/MicroduckLab/nav_work/nav/t49/draw/dev/own_{clip.tag[-4:]}_{f}.png'; cv2.imwrite(fn, cv2.resize(np.hstack(pans), None, fx=1.5, fy=1.5, interpolation=cv2.INTER_NEAREST)); print(fn)
