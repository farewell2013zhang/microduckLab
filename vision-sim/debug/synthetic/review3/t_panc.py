# White-box: unproven outline (held HO px away) on a still cube while the camera pans 3 px/f and H is off by E px/f.
# The cube must not be claimed. argv: E [tex] [HO]
from h import *
E=float(sys.argv[1]); TEX=len(sys.argv)>2 and sys.argv[2]=='tex'; HO=float(sys.argv[3]) if len(sys.argv)>3 else 80
rng=np.random.default_rng(0); Wd=w+400
world=np.full((h,Wd,3),FLOOR,np.float32)
if TEX:
    for x in range(0,Wd,23): world[:,x:x+9]=(135,120,100)
world[110:150,400:440]=G
def frame(k): cx=3*k; return noisy(world[:,cx:cx+w],rng)
Ht=np.array([[1,0,-3+E],[0,1,0],[0,0,1.]])
cm=C.CarriedMask(boxmask(110,400),frame(0))
cm.proven=False; cm.held=cm.poly+np.array([0,-HO]); cm.state='out of view'; cm.flow[:]=0
bad=0; first=None
for k in range(1,100):
    r=cm.update(frame(k),Ht); cx=3*k; on=int(r[110:150,max(0,400-cx):max(0,440-cx)].sum()); bad+=on>0
    if on and first is None: first=k; print(k,cm.state,cm.note)
    if 400-cx<0: break
print('E',E,'tex',TEX,'HO',HO,'first claim',first,'frames with mask on still cube',bad,'of',k)
