import sys; sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/t53p')
import prb53 as P, numpy as np, cv2
tag='t42v_l_s217'; clip=P.M.Clip(tag)
n=P.frames('n_sp2',tag); p1=P.frames('p1_sp2',tag)
rows=[]
for f in (3944,3950,3953):
    img=clip.img(f); H,W=img.shape[:2]
    a=np.any(n[f],0); b=np.any(p1[f],0); d=cv2.resize((a&~b).astype(np.uint8),(W,H),interpolation=cv2.INTER_NEAREST)>0
    k=cv2.resize(b.astype(np.uint8),(W,H),interpolation=cv2.INTER_NEAREST)>0
    o=img.copy(); o[k]=(0.5*o[k]+0.5*np.array([255,0,255])).astype(np.uint8); o[d]=(0.4*o[d]+0.6*np.array([255,255,0])).astype(np.uint8)
    cv2.putText(o,f'f{f}',(5,20),0,0.6,(255,255,255),2)
    rows.append(np.hstack([img,o]))
im=np.vstack(rows); cv2.imwrite('/private/tmp/claude-502/s/068559476889/scratchpad/drop.jpg',cv2.resize(im,None,fx=1.2,fy=1.2))
