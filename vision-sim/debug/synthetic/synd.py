import sys; sys.path.insert(0,'/Users/samsung-pc/MicroduckLab/vision-sim')
import numpy as np, cv2
import carried_mask as cm_dbg; from carried_mask import CarriedMask; cm_dbg.DBG=[0,0]
rng=np.random.default_rng(0)
h,w=360,640; I=np.eye(3)
floor=np.full((h,w,3),(150,140,130),np.float32)
def frame(tx, bar):
    f=floor.copy()
    f[110:150,300:340]=(40,170,60)       # still green cube B (distractor)
    if tx is not None: f[max(0,tx):tx+40,300:340]=(40,170,60)   # target, same colour
    if bar is not None: f[60:122,bar:bar+12]=(40,60,190) # thin blue occluder passing in front of B
    return np.clip(f+rng.normal(0,3,f.shape),0,255).astype(np.uint8)
m=np.zeros((h,w),bool); m[40:80,300:340]=True
cm=CarriedMask(m,frame(40,None))
k=0
for tx in list(range(10,-60,-10)):           # target leaves fast to the right
    tx2 = tx if tx>-40 else None
    cm.update(frame(tx2,None),I); k+=1
print('after leaving:',cm.state,cm.note)
for bar in range(250,360,6):
    cm_dbg.DBG[:]=[bar in (298,304,310,316),k]; r=cm.update(frame(None,bar),I); k+=1
    inb=r[110:150,300:340].sum()
    print(k,'bar',bar,cm.state,'mask px',int(r.sum()),'on still cube',int(inb),cm.note)
