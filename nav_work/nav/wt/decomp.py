"""decomp.py MCRUN.jsonl [SLAMOUT.jsonl]: where the doorway width goes. Same ToF points, four ways to place them:
 A truth pose per frame, 5 cm cells in the world;
 B node-anchored: every 2 m of odometry travel a node starts at the TRUE pose; inside a node the points follow the
   logged odometry from the node start (the within-node drift SLAM cannot fix); cells counted at 5 cm in the node frame,
   then each cell centre moved to the world and re-binned (like Slam::grid_rule);
 B0 as B but points binned straight in the world (no re-binning) -> B - B0 is the re-binning loss;
 C a SLAM grid (slam_replay / vnav-twin output), put into the world by a rigid fit of its node poses to truth.
Width = door_free like doorw.py (raw / after 0.13 m + half-cell inflation)."""
import json, sys, math, numpy as np, cv2
sys.path.insert(0, sys.path[0]); from truemap import R, X0, N, width
def tf(p,q): c,s=math.cos(p[2]),math.sin(p[2]); return [p[0]+c*q[0]-s*q[1], p[1]+s*q[0]+c*q[1]]
def rel(a,b):
    c,s=math.cos(a[2]),math.sin(a[2]); dx,dy=b[0]-a[0],b[1]-a[1]
    return [c*dx+s*dy,-s*dx+c*dy,(b[2]-a[2]+math.pi)%(2*math.pi)-math.pi]
def comp(a,b): q=tf(a,b[:2]); return [q[0],q[1],a[2]+b[2]]
f=sys.argv[1]
A=[np.zeros((N,N),int) for _ in range(2)]; B={}; B0=[np.zeros((N,N),int) for _ in range(2)]
node=None; trav=0; last=None; ntrav=-1e9
def put(M,x,y,k): M[k][int((y-X0)/R),int((x-X0)/R)]+=1
for l in open(f):
    if not l.startswith('{"d_odom'): continue
    d=json.loads(l); m=d.get('mcl')
    od=d['odom']; tru=d['truth']
    if last is not None: trav+=math.hypot(od[0]-last[0],od[1]-last[1])
    last=od
    if trav-ntrav>=2.0: node=(od,tru,{}); ntrav=trav; B[len(B)]=node
    if not m: continue
    r=rel(node[0],od); K=float(__import__("os").environ.get("SCALE","1")); r=[r[0]*K,r[1]*K,r[2]]; wpose=comp(node[1],r)
    for k,key in ((1,'zh'),(0,'zf')):
        for p in m[key]:
            put(A,*tf(tru,p),k); put(B0,*tf(wpose,p),k)
            q=tf(r,p); cell=(math.floor(q[0]/R),math.floor(q[1]/R)); e=node[2].setdefault(cell,[0,0]); e[k]+=1
Bm=[np.zeros((N,N),int) for _ in range(2)]
for od,tru,cells in B.values():
    for (i,j),e in cells.items():
        x,y=tf(tru,[(i+.5)*R,(j+.5)*R])
        for k in range(2): Bm[k][int((y-X0)/R),int((x-X0)/R)]+=e[k]
rule=lambda M:(M[1]>=2)&(2*M[1]>=M[0])
out=[]
for name,M in (('A truth',A),('B0 node, no rebin',B0),('B node, rebin',Bm)):
    w=width(rule(M)); out.append(f'{name} {w[0]*100:.0f}/{w[1]*100:.0f}')
if len(sys.argv)>2:
    s=sys.argv[2]; J=json.load(open(s+'.slam.json'))
    P=np.array([n['pose'][:2] for n in J['nodes'] if n.get('truth')]); Q=np.array([n['truth'][:2] for n in J['nodes'] if n.get('truth')])
    pc,qc=P.mean(0),Q.mean(0); U,S_,Vt=np.linalg.svd((P-pc).T@(Q-qc)); Rm=(U@Vt).T
    if np.linalg.det(Rm)<0: Vt[-1]*=-1; Rm=(U@Vt).T
    t=qc-Rm@pc; ang=math.atan2(Rm[1,0],Rm[0,0])
    b=open(s+'.slam.grid','rb').read(); nl=b.index(b'\n'); h=json.loads(b[:nl]); g=np.frombuffer(b[nl+1:],np.uint8).reshape(h['h'],h['w'])
    ob=np.zeros((N,N),bool)  # sample the SLAM grid at 1 cm into a world grid at 5 cm? keep 1 cm via doorw logic instead
    import subprocess
    xs=np.arange(0.80,1.001,0.01); ys=np.arange(-0.10,1.05,0.01); X,Y=np.meshgrid(xs,ys)
    Ri=Rm.T; mx=Ri[0,0]*(X-t[0])+Ri[0,1]*(Y-t[1]); my=Ri[1,0]*(X-t[0])+Ri[1,1]*(Y-t[1])
    mi=np.floor((mx-h['x0'])/h['res']).astype(int); mj=np.floor((my-h['y0'])/h['res']).astype(int)
    ok=(mi>=0)&(mj>=0)&(mi<h['w'])&(mj<h['h']); cell=np.full(X.shape,3); cell[ok]=g[mj[ok],mi[ok]]
    dob=cv2.distanceTransform((g!=1).astype(np.uint8),cv2.DIST_L2,5)*h['res']; dd=np.full(X.shape,9.0); dd[ok]=dob[mj[ok],mi[ok]]
    def rl(b):
        m=c=0
        for v in b: c=c+1 if v else 0; m=max(m,c)
        return m
    raw=min(rl(cell[:,k]!=1) for k in range(len(xs))); inf=min(rl((cell[:,k]!=1)&(dd[:,k]>=0.155)) for k in range(len(xs)))
    out.append(f'C slam {raw}/{inf} (fit rot {math.degrees(ang):+.1f})')
print(f.split('/')[-1]+': door free raw/inflated cm: '+'; '.join(out))
