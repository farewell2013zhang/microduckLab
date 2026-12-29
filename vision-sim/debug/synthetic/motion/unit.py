# motion_evidence on its own: still cube under covers, moving cube, textured floor, light change.
import sys; sys.path.insert(0,'/Users/samsung-pc/MicroduckLab/vision-sim')
import numpy as np, cv2, time
import motion_evidence as M
rng=np.random.default_rng(0); h,w=360,640
def floor(tex):
    f=np.full((h,w,3),(150,140,130),np.float32)
    if tex: f[:, (np.arange(w)//10)%2==1]+=(-25,-20,-15)
    return f
def scene(cx,cover_x=None,cover_col=None,tex=False,gain=1.0):
    f=floor(tex); f[150:190,cx:cx+40]=(40,170,60)
    if cover_x is not None: f[120:220,cover_x:cover_x+12]=cover_col
    return np.clip(f*gain+rng.normal(0,3,f.shape),0,255).astype(np.uint8)
def own(rgb):
    lab=cv2.GaussianBlur(rgb,(5,5),0).astype(np.float32)+1; c=lab[...,:2]/lab.sum(2,keepdims=True)
    return np.linalg.norm(c-np.array([40/271,170/271]),axis=2)<0.06
valid=np.ones((h,w),bool)
def run(a,b,label,world=1.2**2):
    fa,fb=M.features(a),M.features(b); sig=M.noise_levels(fb,fa,valid)
    m=own(b).astype(np.uint8); c,_=cv2.findContours(m,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE)
    poly=max(c,key=len).reshape(-1,2).astype(float)
    t=time.perf_counter(); r=M.side_motion(poly,fb,fa,own(b),own(a),valid,sig); ms=(time.perf_counter()-t)*1000
    if r is None: print(f'{label:42s} unmeasurable  {ms:.1f} ms'); return
    v,cov,n=r; print(f'{label:42s} shift ({v[0]:+.2f},{v[1]:+.2f}) sd ({np.sqrt(cov[0,0]):.2f},{np.sqrt(cov[1,1]):.2f}) sides {n:2d} moved(world 1.2px) {M.moved(v,cov,world)} moved(exact) {M.moved(v,cov,0)}  {ms:.1f} ms')
for col in [(40,60,190),(30,30,30),(100,95,90),(165,155,145)]:
    for x in (280,300,320):
        run(scene(300,x-8,col),scene(300,x,col),f'still, cover {col} at {x} (+8/f)')
run(scene(300,250,(40,60,190)),scene(300,290,(40,60,190)),'still, thin bar jumping 40 px/f')
for v in (1,4,12):
    run(scene(300),scene(300+v),f'moving {v} px/f, plain floor')
    run(scene(300,tex=True),scene(300+v,tex=True),f'moving {v} px/f, striped floor')
run(scene(300),scene(300,gain=1.15),'still, light +15%')
run(scene(300),scene(303,gain=0.85),'moving 3 px/f, light -15%')
