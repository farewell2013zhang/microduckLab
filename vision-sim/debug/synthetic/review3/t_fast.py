# Target leaves through the top (as t_occ); a bar (width BW, colour COL) sweeps across the still same-colour cube at V px/f.
# argv: V BW COL
from h import *
V=int(sys.argv[1]); BW=int(sys.argv[2]); col=tuple(int(c) for c in sys.argv[3].split(','))
rng=np.random.default_rng(0)
def frame(tx,bar):
    f=np.full((h,w,3),FLOOR,np.float32); f[110:150,300:340]=G
    if tx is not None: box(f,tx,300)
    if bar is not None: f[60:200,max(0,bar):max(0,bar+BW)]=col
    return noisy(f,rng)
cm=C.CarriedMask(boxmask(40,300),frame(40,None))
for tx in range(10,-60,-10): cm.update(frame(tx if tx>-40 else None,None),I)
print('after leaving:',cm.state,cm.note)
bad=0
for rep in range(3):
  for bar in range(200,440,V):
    r=cm.update(frame(None,bar),I); on=int(r[110:150,300:340].sum()); bad+=on>0
    if on>0 or bar%60<V: print('bar',bar,cm.state,int(r.sum()),on,cm.note)
  for k in range(5): r=cm.update(frame(None,None),I); on=int(r[110:150,300:340].sum()); bad+=on>0
print('V',V,'BW',BW,'COL',col,'frames with mask on still cube',bad)
