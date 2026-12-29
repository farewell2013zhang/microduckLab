# synpos with the camera panning 3 px/frame and the homography off by E px (warp error the code says it forgives: 2 px).
import sys; sys.path.insert(0,'/Users/samsung-pc/MicroduckLab/vision-sim')
import numpy as np, carried_mask as C
E=float(sys.argv[1]); TEX=len(sys.argv)>2
rng=np.random.default_rng(1); h,w=360,640; Wd=w+400
world=np.full((h,Wd,3),(150,140,130),np.float32)
if TEX:  # wood-like stripes so the floor has structure
    for x in range(0,Wd,23): world[:,x:x+9]=(135,120,100)
cube=(110,150,520,560)
def frame(k,tx):
    f=world.copy(); f[cube[0]:cube[1],cube[2]:cube[3]]=(40,170,60)
    if tx is not None: f[max(0,tx):max(0,tx+40),400:440]=(40,170,60)
    cx=3*k; return np.clip(f[:,cx:cx+w]+rng.normal(0,3,(h,w,3)),0,255).astype(np.uint8), cx
Ht=np.array([[1,0,-3+E],[0,1,0],[0,0,1.]])
k=0; f,cx=frame(k,40); m=np.zeros((h,w),bool); m[40:80,400-cx:440-cx]=True
cm=C.CarriedMask(m,f)
for tx in range(30,-60,-10): k+=1; f,_=frame(k,tx if tx>-40 else None); cm.update(f,Ht)
first=None; oncube=0
for i,tx in enumerate(range(-36,150,6)):
    k+=1; f,cx=frame(k,tx); r=cm.update(f,Ht)
    on=int(r[max(0,tx):max(0,tx+40),max(0,400-cx):max(0,440-cx)].sum()); c=int(r[cube[0]:cube[1],max(0,cube[2]-cx):max(0,cube[3]-cx)].sum())
    oncube+=c>0
    if on>0 and first is None: first=(i,tx)
print('E',E,'tex',TEX,'target first masked (i,top row)',first,'frames with mask on still cube',oncube,'final',cm.state,cm.note)
