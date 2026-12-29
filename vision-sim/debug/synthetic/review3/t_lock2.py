# White-box lockout: after a loss the outline (unproven, held 80 px away) is fitted on still cube C and waits as candidate.
# Real target T (same colour, 20x20... same size as C) moves right at 4 px/f along row 150+DY, passing C.
# argv: DY [size]
from h import *
DY=int(sys.argv[1]); S=int(sys.argv[2]) if len(sys.argv)>2 else 20; V=int(sys.argv[3]) if len(sys.argv)>3 else 4
rng=np.random.default_rng(0); Cx=300
def frame(tx,ty):
    f=np.full((h,w,3),FLOOR,np.float32); box(f,150,Cx,S)
    if tx is not None: box(f,ty,tx,S)
    return noisy(f,rng)
cm=C.CarriedMask(boxmask(150,Cx,S),frame(None,0))
cm.proven=False; cm.held=cm.poly+np.array([0,-80.]); cm.state='out of view'; cm.flow[:]=0
ty=150+DY; vis_nomask=onC=n=0
for k in range(3): r=cm.update(frame(None,0),I); row('pre',cm,r)
X0=int(sys.argv[4]) if len(sys.argv)>4 else -120
for tx in range(Cx+X0,Cx+300,V):
    r=cm.update(frame(tx,ty),I); n+=1
    c=int(r[150:150+S,Cx:Cx+S].sum()); t=int((boxmask(ty,tx,S)&r).sum())
    vis_nomask+= t==0; onC+=c>0
    row(n,cm,r,tx=tx,onC=c,onT=t)
print('DY',DY,'S',S,'V',V,'frames T in view w/o mask on T',vis_nomask,'of',n,'frames with mask on C',onC)
