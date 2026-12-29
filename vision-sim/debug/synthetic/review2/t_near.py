# White-box: outline unproven, sitting on a still cube B; a same-colour target A moves past at a gap G.
import sys; sys.path.insert(0,'/Users/samsung-pc/MicroduckLab/vision-sim')
import numpy as np, carried_mask as C
G=int(sys.argv[1])
rng=np.random.default_rng(0); h,w=360,640; I=np.eye(3)
floor=np.full((h,w,3),(150,140,130),np.float32)
def frame(ax):
    f=floor.copy(); f[150:190,300:340]=(40,170,60)            # still cube B
    if ax is not None: f[150:190,ax:ax+40]=(40,170,60) if False else f[150:190,ax:ax+40]
    if ax is not None: f[150-40-G:150-G,ax:ax+40]=(40,170,60) # target A above B, gap G, moving right
    return np.clip(f+rng.normal(0,3,f.shape),0,255).astype(np.uint8)
m=np.zeros((h,w),bool); m[150:190,300:340]=True
cm=C.CarriedMask(m,frame(None))
cm.proven=False; cm.state='out of view'; cm.flow[:]=0   # as after a loss, outline on B
bad=0
for ax in range(200,420,6):
    r=cm.update(frame(ax),I); on=int(r[150:190,300:340].sum()); bad+=on>0
    print(ax,cm.state,int(r.sum()),on,cm.note)
print('GAP',G,'frames with mask on still cube',bad)
