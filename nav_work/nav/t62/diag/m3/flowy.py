"""diag/m3/flowy.py: yard y61c bird: does the DIS flow (rotation pre-warped, as in ref46.pair) follow the bird? Per frame/lag: true compensated
bird shift (truth centroid at k warped into f), SSD template match of the bird patch in the warped frame k, median flow on bird px, on its ring."""
import sys
N='/Users/samsung-pc/MicroduckLab/nav_work/nav'; D=f'{N}/t62'
for p in (f'{N}/t58', f'{N}/t53/e51', f'{N}/seg44', f'{N}/t59', D): sys.path.insert(0, p)
import numpy as np, cv2
import ref46 as M, common61b as CB
tag='y61c_l_s603'; CB.setroot('yard61', tag); clip=M.Clip(tag)
def tmask(f):
    cl=cv2.imread(f'{N}/t61/truth/{tag}/{f:06d}.png',cv2.IMREAD_UNCHANGED); return cv2.resize((cl==10).astype(np.uint8),(M.W,M.H),interpolation=cv2.INTER_NEAREST)>0
for f in [int(x) for x in sys.argv[1:]]:
    tm=tmask(f); ys,xs=np.nonzero(tm); c=np.array([xs.mean(),ys.mean()])
    ring=(cv2.dilate(tm.astype(np.uint8),np.ones((15,15),np.uint8))>0)&~(cv2.dilate(tm.astype(np.uint8),np.ones((5,5),np.uint8))>0)
    Ir=clip.img(f); Gr=M.gray(Ir)
    for k in (1,2,4,8):
        g=f-k; tk=tmask(g)
        if tk.sum()<3: continue
        R_,t_=clip.rel(f,g); Hm=M.KH@R_@np.linalg.inv(M.KH)
        y0,x0=np.nonzero(tk); ck=np.array([x0.mean(),y0.mean(),1.0])
        # truth centroid of frame g expressed in frame f's (pre-warped) coordinates: invert Hm (maps f px -> g px)
        w=np.linalg.inv(Hm)@ck; w=w[:2]/w[2]; true=w-c          # where the bird is in warped g, relative to f
        fl,valid,_=M.pair(clip,f,g,Ir,Gr)[:3]
        fb=np.median(fl[tm],0); fr=np.median(fl[ring],0); vb=valid[tm].mean()
        Ikw=cv2.warpPerspective(clip.img(g),Hm,(M.W,M.H),flags=cv2.INTER_LINEAR|cv2.WARP_INVERSE_MAP,borderMode=cv2.BORDER_REPLICATE)
        bx0,bx1,by0,by1=xs.min()-1,xs.max()+2,ys.min()-1,ys.max()+2; T=Ir[by0:by1,bx0:bx1].astype(np.float32); Mk=np.repeat(tm[by0:by1,bx0:bx1,None],3,2).astype(np.float32)
        S_=15; Sx=Ikw[max(by0-S_,0):by1+S_,max(bx0-S_,0):bx1+S_].astype(np.float32)
        res=cv2.matchTemplate(Sx,T,cv2.TM_SQDIFF,mask=Mk); dy,dx=np.unravel_index(np.argmin(res),res.shape)
        tmv=np.array([dx-(bx0-max(bx0-S_,0)),dy-(by0-max(by0-S_,0))]); s0=float(np.sqrt(res[by0-max(by0-S_,0),bx0-max(bx0-S_,0)]/Mk.sum())); s1=float(np.sqrt(res.min()/Mk.sum()))
        print(f'f{f} lag{k} rot{np.degrees(np.arccos(np.clip((np.trace(R_)-1)/2,-1,1))):.1f} true({true[0]:+.1f},{true[1]:+.1f}) match({tmv[0]:+d},{tmv[1]:+d}) ssd0 {s0:.1f} ssdmin {s1:.1f} | flow bird({fb[0]:+.1f},{fb[1]:+.1f}) ring({fr[0]:+.1f},{fr[1]:+.1f}) valid {vb:.2f}')
