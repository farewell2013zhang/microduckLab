# synd variant: covering bar of various colours (achromatic ones near floor chroma)
import sys; sys.path.insert(0,'/Users/samsung-pc/MicroduckLab/vision-sim')
import numpy as np
from carried_mask import CarriedMask
col=tuple(int(c) for c in sys.argv[1].split(','))
rng=np.random.default_rng(0); h,w=360,640; I=np.eye(3)
floor=np.full((h,w,3),(150,140,130),np.float32)
def frame(tx,bar):
    f=floor.copy(); f[110:150,300:340]=(40,170,60)
    if tx is not None: f[max(0,tx):tx+40,300:340]=(40,170,60)
    if bar is not None: f[60:122,bar:bar+12]=col
    return np.clip(f+rng.normal(0,3,f.shape),0,255).astype(np.uint8)
m=np.zeros((h,w),bool); m[40:80,300:340]=True
cm=CarriedMask(m,frame(40,None))
for tx in range(10,-60,-10): cm.update(frame(tx if tx>-40 else None,None),I)
print('after leaving:',cm.state,cm.note)
bad=0
for bar in range(250,360,6):
    r=cm.update(frame(None,bar),I); on=int(r[110:150,300:340].sum()); bad+=on>0
    print('bar',bar,cm.state,int(r.sum()),on,cm.note)
print('COLOUR',col,'frames with mask on still cube',bad)
