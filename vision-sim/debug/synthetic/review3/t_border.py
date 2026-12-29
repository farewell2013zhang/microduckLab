# Target (green 40x40) moves left 4 px/f and vanishes at x 140..180. A STILL green cube sits at the left
# frame border (x 0..60, y 150..210); a blue cover over its right part (from x=COVER0) slides right at V px/f
# from frame 5 (uncovering it), or MODE=two: still cube mid-frame between two dark legs moving right.
import sys; sys.path.insert(0,'/Users/samsung-pc/MicroduckLab/vision-sim')
import numpy as np, carried_mask as C
V=int(sys.argv[1]); MODE=sys.argv[2] if len(sys.argv)>2 else 'border'
rng=np.random.default_rng(4); h,w=360,640; I=np.eye(3); G=(40,170,60)
floor=np.full((h,w,3),(150,140,130),np.float32)
def frame(tx,k):
    f=floor.copy()
    if tx is not None: f[150:190,tx:tx+40]=G
    off=max(0,k-5)*V
    if MODE=='border':
        f[150:210,0:60]=G; f[120:240,20+off:220+off]=(40,60,190)
    else:
        f[150:210,60:120]=G; f[100:260,max(0,0+off):70+off]=(30,30,30); f[100:260,90+off:160+off]=(30,30,30)
    return np.clip(f+rng.normal(0,3,f.shape),0,255).astype(np.uint8)
m=np.zeros((h,w),bool); m[150:190,300:340]=True
cm=C.CarriedMask(m,frame(300,0)); tx=300
while tx>180: tx-=4; cm.update(frame(tx,0),I)
on=0; first=None
cube=(slice(150,210),slice(0,60)) if MODE=='border' else (slice(150,210),slice(60,120))
for k in range(40):
    r=cm.update(frame(None,k),I); a=int(r[cube].sum())
    if a>0:
        on+=1
        if first is None: first=k; print('first mask on still cube frame',k,cm.state,cm.note,'flow',cm.flow)
print(f'V {V} {MODE}: frames with mask on still cube {on}/40 first {first}; last {cm.state} {cm.note}')
