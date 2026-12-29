import sys; sys.path.insert(0,'/Users/samsung-pc/MicroduckLab/vision-sim')
import numpy as np, cv2
from carried_mask import CarriedMask
COL=tuple(int(c) for c in sys.argv[1].split(","))
rng=np.random.default_rng(0)
h,w=360,640; I=np.eye(3)
floor=np.full((h,w,3),(150,140,130),np.float32)
def frame(tx, occ):
    f=floor.copy()
    f[110:150,300:340]=(40,170,60)
    if tx is not None: f[max(0,tx):tx+40,300:340]=(40,170,60)
    if occ is not None: f[100:160,occ:occ+60]=COL   # big blue box in front, sliding right, uncovering
    return np.clip(f+rng.normal(0,3,f.shape),0,255).astype(np.uint8)
m=np.zeros((h,w),bool); m[40:80,300:340]=True
cm=CarriedMask(m,frame(40,290))
for tx in range(30,-60,-10): cm.update(frame(tx if tx>-40 else None,290),I)
print('after leaving:',cm.state,cm.note)
k=0
for occ in list(range(290,350,4))+[350]*25:
    r=cm.update(frame(None,occ),I); k+=1
    print(k,'occ',occ,cm.state,'mask',int(r.sum()),cm.note)
