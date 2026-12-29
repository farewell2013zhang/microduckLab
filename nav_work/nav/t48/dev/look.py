import sys; sys.path.insert(0,'/Users/samsung-pc/MicroduckLab/nav_work/nav/t48'); sys.path.insert(0,'/Users/samsung-pc/MicroduckLab/nav_work/nav/seg44')
import numpy as np, cv2, ref46 as M, ref47 as Q, core48 as C, render44 as R4, diag48 as G
out=[]
for tag,f in [(a.split(':')[0],int(a.split(':')[1])) for a in sys.argv[2:]]:
    clip=M.Clip('t42v_l_'+tag); S=dict(np.load(f'{M.N}/seg44/seg/t42v_l_{tag}.seg44.npz'))
    F=C.build_F(clip,f); tm=cv2.resize(R4.mask_of(S,f).astype(np.uint8),(M.W,M.H),interpolation=cv2.INTER_NEAREST)>0
    im=clip.img(f).copy(); a=im.copy(); b=im.copy()
    b[F['mv']]=(0,255,255)
    lab,edge=Q.zones(F)
    for g in F['regs']+F['cand']:
        cs,_=cv2.findContours(g['mask'].astype(np.uint8),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE); cv2.drawContours(b,cs,-1,(255,0,255) if any(g is x for x in F["regs"]) else (255,128,0),1)
        body,_=Q.fill_body(F,lab,edge,g['mask'],g['fit'])
        if body is not None:
            cs,_=cv2.findContours(body.astype(np.uint8),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE); cv2.drawContours(b,cs,-1,(0,0,255),1)
    cs,_=cv2.findContours(tm.astype(np.uint8),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE); cv2.drawContours(a,cs,-1,(0,255,0),1)
    p=np.hstack([a,b]); cv2.putText(p,f'{tag} {f}',(2,12),0,0.4,(255,255,255),1); out.append(p)
cv2.imwrite(sys.argv[1],np.hstack(out))
