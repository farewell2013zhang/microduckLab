# (a) MODE=band: 40x40 target moves right V px/f through a still shadow band (everything x DARK inside it, 70 px wide).
# (b) MODE=cast: target leaves through the top, returns moving down V px/f with its own cast shadow (floor x DARK)
#     12 px wide on its trailing (upper) side and right side, moving with it. Also a still cube with the same shadow.
# argv: MODE V DARK
from h import *
MODE=sys.argv[1]; V=int(sys.argv[2]); DARK=float(sys.argv[3])
rng=np.random.default_rng(0)
if MODE=='band':
    def frame(tx):
        f=np.full((h,w,3),FLOOR,np.float32); box(f,150,tx); f[:,300:370]*=DARK; return noisy(f,rng)
    tx=150; cm=C.CarriedMask(boxmask(150,tx),frame(tx)); nomask=0; n=0
    while tx<480:
        tx+=V; r=cm.update(frame(tx),I); n+=1; t=int((boxmask(150,tx)&r).sum()); nomask+= t==0
        if t==0 or n%10==0: row(n,cm,r,tx=tx,onT=t,mask=int(r.sum()))
    print('band V',V,'DARK',DARK,'frames without mask on target',nomask,'of',n)
else:
    def frame(ty):
        f=np.full((h,w,3),FLOOR,np.float32)
        f[98:150,420:472]*=DARK; f[110:150,420:460]=G       # still cube with its shadow
        if ty is not None:
            f[max(0,ty-12):max(0,ty+40),300:352]*=DARK; box(f,ty,300)
        return noisy(f,rng)
    cm=C.CarriedMask(boxmask(40,300),frame(40))
    for ty in range(30,-60,-10): cm.update(frame(ty if ty>-52 else None),I)
    ty=-52; first=None; nomask=0; n=0; oncube=0
    while ty<300:
        ty+=V; r=cm.update(frame(ty),I); n+=1
        t=int((boxmask(ty,300)&r).sum()); c=int(r[110:150,420:460].sum()); oncube+=c>0
        if ty>=0 and t==0: nomask+=1
        if first is None and t>0: first=(n,ty)
        if n<=4 or (ty>=0 and t==0) or c>0: row(n,cm,r,ty=ty,onT=t,onCube=c)
    print('cast V',V,'DARK',DARK,'first',first,'frames fully in view w/o mask',nomask,'frames with mask on cube',oncube)
