# Target leaves through the top, returns moving down at V px/frame. Frames fully in view without a mask.
import sys; sys.path.insert(0,'/Users/samsung-pc/MicroduckLab/vision-sim')
import numpy as np, carried_mask as C
V=int(sys.argv[1])
rng=np.random.default_rng(1); h,w=360,640; I=np.eye(3)
floor=np.full((h,w,3),(150,140,130),np.float32)
def frame(tx):
    f=floor.copy()
    if tx is not None and tx+40>0: f[max(0,tx):tx+40,300:340]=(40,170,60)
    return np.clip(f+rng.normal(0,3,f.shape),0,255).astype(np.uint8)
m=np.zeros((h,w),bool); m[40:80,300:340]=True
cm=C.CarriedMask(m,frame(40))
for tx in range(30,-60,-10): cm.update(frame(tx),I)
tx=-40; first=None; inview_nomask=0; n=0
while tx<200:
    tx+=V; r=cm.update(frame(tx),I); n+=1
    if r.sum()>0 and first is None: first=(n,tx)
    if tx>=0 and r.sum()==0: inview_nomask+=1
    if n<=3 or (first and first[0]==n): print(n,tx,cm.state,int(r.sum()),cm.note)
print('V',V,'first mask at frame/top',first,'frames fully in view with no mask',inview_nomask,'last',cm.state,cm.note)
