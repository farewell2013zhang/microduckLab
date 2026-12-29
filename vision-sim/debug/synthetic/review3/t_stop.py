# Target 40x40 moves right 6 px/f. A blue 80x80 cover arrives and covers it for K frames; target moves M more px while
# covered, then stops; cover moves away upward at 20 px/f. Count frames the target is fully in view without a mask.
# argv: K M [E camera-pan warp error px/frame, camera pans 3 px/f]
from h import *
K=int(sys.argv[1]); M=int(sys.argv[2]); E=float(sys.argv[3]) if len(sys.argv)>3 else 0.0
rng=np.random.default_rng(0); Wd=w+600
world=np.full((h,Wd,3),FLOOR,np.float32)
for x in range(0,Wd,23): world[:,x:x+9]=(140,128,116)
pan=3 if len(sys.argv)>3 else 0
Ht=np.array([[1,0,-pan+E],[0,1,0],[0,0,1.]])
def frame(k,tx,cy):
    f=world.copy(); box(f,150,tx)
    if cy is not None: f[max(0,cy):max(0,cy+80),tx0c-20:tx0c+60]=(40,60,190)
    cx=pan*k; return noisy(f[:,cx:cx+w],rng), cx
tx=150; k=0; tx0c=0
f,cx=frame(k,tx,None); cm=C.CarriedMask(boxmask(150,tx-cx),f)
while tx<260: k+=1; tx+=6; f,cx=frame(k,tx,None); r=cm.update(f,Ht)
tx0c=tx; row('before cover',cm,r)
for j in range(K):
    k+=1; tx+= min(6, M-6*j) if 6*j<M else 0; f,cx=frame(k,tx,130); r=cm.update(f,Ht); row('covered',cm,r,tx=tx)
nomask=n=0
for cy in list(range(110,-90,-20))+[None]*40:
    k+=1; f,cx=frame(k,tx,cy); r=cm.update(f,Ht); n+=1
    full = cy is None or cy+80<=150
    tm=boxmask(150,tx-cx); t=int((tm&r).sum()); iou=t/max(1,int((tm|r).sum())); nomask+= full and t==0; bad=globals().get('bad',0)+(full and iou<0.5); globals()['bad']=bad
    if n<=14 or n%8==0: row(n,cm,r,cy=cy,onT=t,mask=int(r.sum()))
print('frames fully in view with IoU<0.5',bad); print('K',K,'M',M,'E',E,'frames target fully in view without mask',nomask,'of',sum(1 for c in list(range(110,-90,-20))+[None]*40 if c is None or c+80<=150))
