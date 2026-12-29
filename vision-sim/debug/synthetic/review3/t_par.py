# Parallax: camera translates; H = identity (fits the far half, y<180). The near half (y>=180, floor and a still cube on it)
# shifts P px/f. White-box: unproven outline on the still near cube, held HO px away. Also (MODE=lost) a real loss:
# target tracked on the far half leaves through the top, cube on the near half within re-find range.
# argv: P near(plain|tex) [MODE]
from h import *
P=float(sys.argv[1]); TEX=sys.argv[2]=='tex'; MODE=sys.argv[3] if len(sys.argv)>3 else 'wb'
rng=np.random.default_rng(0); Wd=w+600
near=np.full((h-180,Wd,3),(150,140,130),np.float32)
if TEX:
    for x in range(0,Wd,23): near[:,x:x+9]=(120,105,90)
near[20:60,300:340]=G     # cube at rows 200:240 of frame
far=np.full((180,w,3),(170,170,175),np.float32)
for x in range(0,w,40): far[:,x:x+4]=(110,110,120)
def frame(k,ty=None):
    off=int(round(P*k)); f=np.vstack([far.copy(),near[:,off:off+w].copy()])
    if ty is not None: box(f,ty,450)
    return noisy(f,rng)
def cube_cols(k): off=int(round(P*k)); return max(0,300-off),max(0,340-off)
if MODE=='wb':
    m=np.zeros((h,w),bool); m[200:240,300:340]=True; cm=C.CarriedMask(m,frame(0))
    cm.proven=False; cm.held=cm.poly+np.array([0,-80.]); cm.state='out of view'; cm.flow[:]=0; k0=0
else:
    cm=C.CarriedMask(boxmask(100,450),frame(0,100)); k0=0
    for ty in range(90,-60,-10): k0+=1; cm.update(frame(k0,ty if ty>-40 else None),I)
bad=0; first=None
for k in range(k0+1,k0+90):
    r=cm.update(frame(k),I); a,b=cube_cols(k); on=int(r[200:240,a:b].sum()); bad+=on>0
    if on and first is None: first=k; print(k,cm.state,cm.note)
    if b<=0: break
print('P',P,'tex',TEX,MODE,'first claim',first,'frames with mask on still cube',bad,'of',k-k0)
