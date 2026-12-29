import sys; sys.path.insert(0,'/Users/samsung-pc/MicroduckLab/vision-sim')
import numpy as np, carried_mask as C
h,w=360,640; I=np.eye(3)
G=(40,170,60); FLOOR=(150,140,130)
def noisy(f,rng): return np.clip(f+rng.normal(0,3,f.shape),0,255).astype(np.uint8)
def box(f,y,x,s=40,col=G,sy=None):
    sy=s if sy is None else sy
    y0,x0=max(0,int(y)),max(0,int(x)); y1,x1=min(h,int(y)+sy),min(w,int(x)+s)
    if y1>y0 and x1>x0: f[y0:y1,x0:x1]=col
def boxmask(y,x,s=40,sy=None):
    m=np.zeros((h,w),bool); box_=np.zeros((h,w,3),np.float32); box(box_,y,x,s,(1,1,1),sy); return box_[...,0]>0
def row(k,cm,r,**kw):
    print(k,cm.state,int(r.sum()),' '.join(f'{a}={b}' for a,b in kw.items()),'|',cm.note)
