# Proven target (20x20) moving right 6 px/f goes behind a still blue post; still same-colour cube just past it.
import sys; sys.path.insert(0,'/Users/samsung-pc/MicroduckLab/vision-sim')
import numpy as np, carried_mask as C
GAP=int(sys.argv[1]); STOP=len(sys.argv)>2
rng=np.random.default_rng(0); h,w=360,640; I=np.eye(3)
floor=np.full((h,w,3),(150,140,130),np.float32)
P0,P1=300,330           # post columns
B0=P1+GAP               # cube B columns B0:B0+20
def frame(ax):
    f=floor.copy(); f[150:170,B0:B0+20]=(40,170,60)
    if ax is not None: f[150:170,ax:ax+20]=(40,170,60)
    f[120:200,P0:P1]=(40,60,190)
    return np.clip(f+rng.normal(0,3,f.shape),0,255).astype(np.uint8)
ax=200; m=np.zeros((h,w),bool); m[150:170,ax:ax+20]=True
cm=C.CarriedMask(m,frame(ax)); bad=0
for k in range(30):
    ax = ax+6 if not (STOP and ax>=304) else ax   # STOP: target stays hidden behind the post
    r=cm.update(frame(ax),I); onB=int(r[150:170,B0:B0+20].sum()); vis=ax<P0-0 or ax>=P1
    if ax+20<=P0 or ax>=P1: pass
    hidden = ax>=P0 and ax+20<=P1
    bad += hidden and onB>0
    print(ax,'hidden' if hidden else '', cm.state,int(r.sum()),'onB',onB,cm.note)
print('GAP',GAP,'stop',STOP,'hidden frames with mask on still cube',bad)
