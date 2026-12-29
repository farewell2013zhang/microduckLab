# Target (green) moves right 4 px/f, vanishes at x 200..240. APPEAR frames later a STILL green cube
# A shows up (uncovered: a cover lifts instantly) at the vanish place + (DX,DY) and never moves.
# Optional identical still twin B (diag). Count frames with a mask on still A.
import sys; sys.path.insert(0,'/Users/samsung-pc/MicroduckLab/vision-sim')
import numpy as np, carried_mask as C
DX,DY,APPEAR=int(sys.argv[1]),int(sys.argv[2]),int(sys.argv[3]); TWIN=sys.argv[4] if len(sys.argv)>4 else 'none'
rng=np.random.default_rng(3); h,w=360,640; I=np.eye(3); G=(40,170,60)
floor=np.full((h,w,3),(150,140,130),np.float32)
ax,ay=200+DX,150+DY
def frame(tx,a):
    f=floor.copy()
    if tx is not None: f[150:190,tx:tx+40]=G
    if a: f[ay:ay+40,ax:ax+40]=G
    if a and TWIN=='diag': f[ay-25:ay+15,ax+50:ax+90]=G
    return np.clip(f+rng.normal(0,3,f.shape),0,255).astype(np.uint8)
m=np.zeros((h,w),bool); m[150:190,100:140]=True
cm=C.CarriedMask(m,frame(100,False)); tx=100
while tx<200: tx+=4; cm.update(frame(tx,False),I)
first=None; on=0; notes=[]
for k in range(200):
    r=cm.update(frame(None,k>=APPEAR),I); a=int(r[ay:ay+40,ax:ax+40].sum())
    if a>0:
        on+=1
        if first is None: first=k; print('first mask on still A at frame',k,'(',k-APPEAR,'after it appeared)',cm.state,cm.note)
    if not notes or notes[-1][1]!=cm.note.split('(')[0]: notes.append((k,cm.note.split('(')[0]))
print([n for n in notes][:12])
print(f'DX {DX} DY {DY} appear {APPEAR} twin {TWIN}: frames with mask on still A {on} of {200-APPEAR}; first {first}')
