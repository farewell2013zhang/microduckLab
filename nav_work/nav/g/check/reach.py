# reach.py RUN ax,ay bx,by : on the final SLAM grid (walked->floor, small clusters ignored), are world points A and B
# connected when obstacles are inflated by r (+half cell) and drops by r+0.08 (unknown passable)?
import sys; sys.path.insert(0,'check')
from recon import *
run=sys.argv[1]; A=[float(v) for v in sys.argv[2].split(',')]; B=[float(v) for v in sys.argv[3].split(',')]
b=open(run+'.jsonl.slam.grid','rb').read(); nl=b.index(b'\n'); h=json.loads(b[:nl]); G=np.frombuffer(b[nl+1:],np.uint8).reshape(h['h'],h['w']).copy()
try:
    wm=np.frombuffer(open(run+'.jsonl.slam.walk','rb').read(),np.uint8).reshape(h['h'],h['w'])>0; G[wm&(G==1)]=0
except Exception: wm=np.zeros(G.shape,bool)
n,lab,st,_=cv2.connectedComponentsWithStats((G==1).astype(np.uint8),connectivity=8)
for k in range(1,n):
    if st[k,4]<=3: G[lab==k]=5
tx,ty,d=[float(v) for v in open(run+'.h2w').read().split(',')]; an=np.radians(d); c,s=np.cos(an),np.sin(an)
def cell(p):
    X,Y=p[0]-tx,p[1]-ty; mx=c*X+s*Y; my=-s*X+c*Y
    return int((my-h['y0'])/0.05),int((mx-h['x0'])/0.05)
ca,cb=cell(A),cell(B)
for name,r in (('normal',0.13),('tight',0.10),('thin',0.05)):
    def dil(mask,rad):
        k=int(np.ceil(rad/0.05)); yy,xx=np.mgrid[-k:k+1,-k:k+1]; ker=((np.hypot(xx,yy)*0.05)<=rad+1e-9).astype(np.uint8)
        return cv2.dilate(mask.astype(np.uint8),ker)>0
    blk=dil(G==1,r+0.025)|dil(G==2,r+0.08+0.025)
    blk&=~wm
    free=(~blk).astype(np.uint8)
    nn,ll=cv2.connectedComponents(free,connectivity=8)
    print(f"{run} {name} r={r}: A{A} blocked={bool(blk[ca])} B{B} blocked={bool(blk[cb])} connected={ll[ca]==ll[cb] and ll[ca]>0}")
