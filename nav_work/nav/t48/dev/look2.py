import sys,pickle; sys.path.insert(0,'/Users/samsung-pc/MicroduckLab/nav_work/nav/t48'); sys.path.insert(0,'/Users/samsung-pc/MicroduckLab/nav_work/nav/seg44')
import numpy as np, cv2, ref46 as M, ref48 as R8, seg48 as SG, core48 as C, render44 as R4
R8.X.update(TRAJ2=1,TNONE=1,BIGZONE=1); SG.PS['OKN']=6
tag='t42v_l_s217'; clip=M.Clip(tag); S=dict(np.load(f'{M.N}/seg44/seg/{tag}.seg44.npz'))
res,B=SG.run(clip,list(range(3945,3965)),C.CACHE,log=print)
out=[]
for f in (3950,3954,3957):
    im=clip.img(f).copy(); tm=cv2.resize(R4.mask_of(S,f).astype(np.uint8),(M.W,M.H),interpolation=cv2.INTER_NEAREST)
    for o in res.values():
        if f in o['track'] and o['start']<=f<=o['end']:
            cs,_=cv2.findContours(o['track'][f].astype(np.uint8),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE); cv2.drawContours(im,cs,-1,(0,0,255),1)
    cs,_=cv2.findContours(tm,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE); cv2.drawContours(im,cs,-1,(0,255,0),1); out.append(im)
cv2.imwrite('dev/l2.jpg',np.hstack(out))
