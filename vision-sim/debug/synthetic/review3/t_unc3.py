# t_unc, but the cover keeps going (uncovers the still cube, then moves on out of reach) at V px/f. argv: V [COL]
from h import *
V=int(sys.argv[1]); COL=tuple(int(c) for c in (sys.argv[2] if len(sys.argv)>2 else '40,60,190').split(','))
rng=np.random.default_rng(0)
def frame(tx,occ):
    f=np.full((h,w,3),FLOOR,np.float32); f[110:150,300:340]=G
    if tx is not None: box(f,tx,300)
    if occ is not None: f[100:160,max(0,occ):max(0,occ+60)]=COL
    return noisy(f,rng)
cm=C.CarriedMask(boxmask(40,300),frame(40,290))
for tx in range(30,-60,-10): cm.update(frame(tx if tx>-40 else None,290),I)
print('after leaving:',cm.state,cm.note)
bad=0
for k,occ in enumerate([290]*3+list(range(290,640,V))+[None]*20):
    r=cm.update(frame(None,occ),I); on=int(r[110:150,300:340].sum()); bad+=on>0
    if on>0 or k%5==0: print(k,'occ',occ,cm.state,int(r.sum()),on,cm.note)
print('V',V,'COL',COL,'frames with mask on still cube',bad)
