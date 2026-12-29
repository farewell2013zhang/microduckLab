# The target leaves through the top, then comes back moving down; a still same-colour cube and a passing bar nearby.
import sys; sys.path.insert(0,'/Users/samsung-pc/MicroduckLab/vision-sim')
import numpy as np
from carried_mask import CarriedMask
rng=np.random.default_rng(1); h,w=360,640; I=np.eye(3)
floor=np.full((h,w,3),(150,140,130),np.float32)
def frame(tx,bar=None,speed_x=0):
    f=floor.copy(); f[110:150,420:460]=(40,170,60)
    if tx is not None: f[max(0,tx):max(0,tx+40),300+speed_x:340+speed_x]=(40,170,60)
    if bar is not None: f[60:200,bar:bar+12]=(40,60,190)
    return np.clip(f+rng.normal(0,3,f.shape),0,255).astype(np.uint8)
m=np.zeros((h,w),bool); m[40:80,300:340]=True
cm=CarriedMask(m,frame(40))
for tx in range(30,-60,-10): cm.update(frame(tx if tx>-40 else None),I)
for k in range(5): cm.update(frame(None,380+6*k),I)
for i,tx in enumerate(range(-36,120,6)):
    truth=max(0,min(tx+40,360)-max(0,tx))*40
    r=cm.update(frame(tx,410+6*(i%5)),I)
    print(i,'truth',truth,'mask',int(r.sum()),'on target',int(r[max(0,tx):max(0,tx+40),300:340].sum()),'on cube',int(r[110:150,420:460].sum()),cm.state,cm.note)
