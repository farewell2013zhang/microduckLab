import sys, pickle; sys.path.insert(0,'/Users/samsung-pc/MicroduckLab/nav_work/nav/t53/e47'); sys.path.insert(0,'/Users/samsung-pc/MicroduckLab/nav_work/nav/seg44')
import numpy as np, cv2, ref46 as M, ref47 as Q, seg47 as SG, render44 as R4
tag='t42v_l_s218'; clip=M.Clip(tag); T=clip.T; Z=clip.Z; S=dict(np.load(f'{M.N}/t53/seg/{tag}.seg44.npz'))
out={}
for name,a,b in [('pos',170.0,174.0),('neg',450.0,454.5)]:
    fr=[f for f in range(len(T)) if a-0.01<=T[f]<=b+0.01]
    res,B=SG.run(clip,fr,'dev/Fc'); out[name]=(fr,res)
    for oi,o in res.items():
        for f in fr:
            tm=R4.mask_of(S,f) if Z['npx'][f]>0 else np.zeros((640,360),bool)
            tmh=cv2.resize(tm.astype(np.uint8),(M.W,M.H),interpolation=cv2.INTER_NEAREST)>0
            m=o['track'].get(f); lab='SEG' if (m is not None and o['start']<=f<=o['end']) else ''
            print(f"{f} {T[f]:.2f} sp{Z['tspeed'][f]:.2f} npx{Z['npx'][f]} {lab} iou{Q.iou(m,tmh) if m is not None else -1:.2f} {o['info'].get(f,'')} s{o['still'].get(f,'')}")
pickle.dump(out,open('dev/b_out.pkl','wb'))
