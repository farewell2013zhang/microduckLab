# White-box: after a loss (held 80 px away) the unproven outline sits on a still cube that a cover is sliding off at V px/f
# and keeps going. The cube must never be claimed. argv: V [COL] [W cover width]
from h import *
V=int(sys.argv[1]); COL=tuple(int(c) for c in (sys.argv[2] if len(sys.argv)>2 else '40,60,190').split(',')); CW=int(sys.argv[3]) if len(sys.argv)>3 else 60
rng=np.random.default_rng(0)
def frame(occ):
    f=np.full((h,w,3),FLOOR,np.float32); f[110:150,300:340]=G
    if occ is not None: f[100:160,max(0,occ):max(0,occ+CW)]=COL
    return noisy(f,rng)
cm=C.CarriedMask(boxmask(110,300),frame(None))
cm.proven=False; cm.held=cm.poly+np.array([0,-float(sys.argv[4]) if len(sys.argv)>4 else -80.]); cm.state='out of view'; cm.flow[:]=0
bad=0; first=None
for k,occ in enumerate([310]*3+list(range(310,640,V))+[None]*20):
    r=cm.update(frame(occ),I); on=int(r[110:150,300:340].sum()); bad+=on>0
    if on and first is None: first=(k,occ)
    if k<25: print(k,'occ',occ,cm.state,int(r.sum()),on,cm.note)
print('V',V,'COL',COL,'CW',CW,'first claim',first,'frames with mask on still cube',bad)
