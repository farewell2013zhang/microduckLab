import sys; sys.path.insert(0,'/Users/samsung-pc/MicroduckLab/vision-sim')
import numpy as np, cv2, time
import motion_evidence as M
h,w=360,640
GREEN=np.array([40,170,60.])
def own(rgb,col=GREEN,tol=0.06):
    lab=cv2.GaussianBlur(rgb,(5,5),0).astype(np.float32)+1; c=lab[...,:2]/lab.sum(2,keepdims=True)
    return np.linalg.norm(c-np.array([col[0]/col.sum(),col[1]/col.sum()]),axis=2)<tol
def noisy(f,rng,s=3): return np.clip(f+rng.normal(0,s,f.shape),0,255).astype(np.uint8)
def measure(a,b,mask_b=None,col=GREEN,coarse=False,reach=24.0,max_speed=64,valid=None):
    """a earlier, b now (already in the same view). Outline = largest contour of own(b) (or mask_b)."""
    valid=np.ones(a.shape[:2],bool) if valid is None else valid
    fa,fb=M.features(a),M.features(b); sig=M.noise_levels(fb,fa,valid)
    ob,oa=own(b,col),own(a,col)
    m=(ob if mask_b is None else mask_b).astype(np.uint8)
    c,_=cv2.findContours(m,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE)
    poly=max(c,key=len).reshape(-1,2).astype(float)
    prior=(0.,0.)
    if coarse:
        inside=np.zeros(m.shape,np.uint8); cv2.fillPoly(inside,[poly.round().astype(np.int32)],1)
        prior=M.coarse_shift(ob&(inside>0),oa&valid,inside>0,max_speed)
    r=M.side_motion(poly,fb,fa,ob,oa&valid,valid,sig,reach=reach,prior=prior)
    return r,np.asarray(prior)
def fmt(r,prior=None,world=1.44,tests=1):
    if r is None: return 'unmeasurable'
    v,cov,n=r
    s=f'shift ({v[0]:+6.2f},{v[1]:+6.2f}) sd ({np.sqrt(cov[0,0]):.2f},{np.sqrt(cov[1,1]):.2f}) sides {n:2d} moved1.2 {M.moved(v,cov,world,tests)} movedExact {M.moved(v,cov,0)}'
    if prior is not None: s+=f' prior ({prior[0]:+.0f},{prior[1]:+.0f})'
    return s
