# Lockout: 20x20 target moves right 4 px/f; a blue 24x30 cover drops onto it (target stops behind it).
# A still same-colour 20x20 cube C lies 2 px right of the cover, within the fit's reach -> candidate on C.
# After WAIT frames the target comes out moving right along row 150+DY (DY=0: straight into C, DY=22: grazing C's
# bottom, DY=-22 grazing top). argv: DY WAIT
from h import *
DY=int(sys.argv[1]); WAIT=int(sys.argv[2]) if len(sys.argv)>2 else 5
rng=np.random.default_rng(0)
O0,O1=280,304; Cx=306
def frame(tx,ty=150,cover=False):
    f=np.full((h,w,3),FLOOR,np.float32); box(f,150,Cx,20)
    if tx is not None: box(f,ty,tx,20)
    if cover: f[140:180,O0:O1]=(40,60,190)
    return noisy(f,rng)
tx=200; cm=C.CarriedMask(boxmask(150,tx,20),frame(tx))
while tx<284:
    tx+=4; r=cm.update(frame(tx),I)
row('last seen',cm,r,tx=tx)
for k in range(WAIT):
    r=cm.update(frame(tx,cover=True),I); row('hidden',cm,r,onC=int(r[150:170,Cx:Cx+20].sum()))
# emerge: jump to row 150+DY behind the cover (instantly), then move right
ty=150+DY; vis_nomask=onC=n=0; seenT=0
for k in range(45):
    tx+=4; n+=1
    r=cm.update(frame(tx,ty,cover=True),I)
    c=int(r[150:170,Cx:Cx+20].sum()); vis=int((boxmask(ty,tx,20)&~boxmask(140,O0,24,40)).sum())
    t=int((boxmask(ty,tx,20)&r).sum())
    if vis>=200: vis_nomask+= t==0; seenT+=1
    onC+=c>0
    row(n,cm,r,tx=tx,vis=vis,onC=c,onT=t)
print('DY',DY,'WAIT',WAIT,'frames T >=200px visible w/o mask on T',vis_nomask,'of',seenT,'frames with mask on C',onC)
