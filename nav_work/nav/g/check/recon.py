"""recon.py: rebuild the SLAM evidence counts in the WORLD frame from the logged ToF zones (tofz, what SLAM got,
with injected noise) and the camera floor segments (floor.txt), placed with the TRUE pose (approximation of the
SLAM pose), then apply slam.rs grid_rule(2,2) with/without camera floor (w,min), walked->floor, small obstacle
clusters<=3 -> SMALL, and explore.rs frontier detection (open_frac 0.5, min_width 0.30). No reachability.
"""
import json, numpy as np, cv2, bisect
SRES=0.05
def load(run):
    R=[]
    for l in open(run+'.jsonl'):
        if not l.startswith('{"d_odom'): continue
        d=json.loads(l)
        R.append((d['sim_t'],d['truth'],d.get('tofz'),d['goal'],d.get('mode'),d.get('nav')))
    F=[]
    try:
        for l in open(run+'.floor.txt'):
            v=l.split(); t=float(v[0]); n=int(v[1]); a=np.array(v[2:2+4*n],float).reshape(n,4); F.append((t,a))
    except FileNotFoundError: pass
    return R,F
def key(x,y): return (int(np.floor(x/SRES)),int(np.floor(y/SRES)))
def counts(R,F,t_end,t_lag_pose=0.0):
    acc={}
    walk=set()
    ts=[r[0] for r in R]
    for (t,tr,z,g,m,nv) in R:
        if t>t_end: break
        c,s=np.cos(tr[2]),np.sin(tr[2])
        walk.add(key(tr[0],tr[1]))
        if not z: continue
        for k,name in ((0,'zf'),(1,'zh'),(2,'zd')):
            for x,y in z.get(name,[]):
                kk=key(tr[0]+c*x-s*y,tr[1]+s*x+c*y); e=acc.setdefault(kk,[0,0,0,0]); e[k]+=1
    for (t,a) in F:
        if t>t_end: break
        i=min(max(bisect.bisect_left(ts,t),0),len(R)-1); tr=R[i][1]
        c,s=np.cos(tr[2]),np.sin(tr[2])
        seen=set()
        for ax,ay,bx,by in a:
            pa=(tr[0]+c*ax-s*ay,tr[1]+s*ax+c*ay); pb=(tr[0]+c*bx-s*by,tr[1]+s*bx+c*by)
            L=np.hypot(pb[0]-pa[0],pb[1]-pa[1]); k=max(int(np.ceil(L/(SRES/2))),1)
            for f in np.linspace(0,1,k+1):
                kk=key(pa[0]+f*(pb[0]-pa[0]),pa[1]+f*(pb[1]-pa[1]))
                if kk not in seen:
                    seen.add(kk); acc.setdefault(kk,[0,0,0,0])[3]+=1
    return acc,walk
FLOOR,OBST,DROP,UNK,SMALL=0,1,2,3,5
def grid(acc,walk,cam_w=0.0,cam_min=0,bounds=(-4.6,4.6,-3.6,3.6)):
    i0,j0=int(np.floor(bounds[0]/SRES)),int(np.floor(bounds[2]/SRES)); w=int((bounds[1]-bounds[0])/SRES); h=int((bounds[3]-bounds[2])/SRES)
    g=np.full((h,w),UNK,np.uint8); camonly=np.zeros((h,w),bool); camclr=np.zeros((h,w),bool)
    D=np.zeros((h,w),bool)
    for (i,j),c in acc.items():
        ii,jj=i-i0,j-j0
        if not(0<=ii<w and 0<=jj<h): continue
        if c[2]>0: D[jj,ii]=True
        ob0=c[1]>=2 and 2*c[1]>=c[0]; dr0=c[2]>=2 and c[2]>c[0]
        cc=ob0 and not dr0 and 2*c[1] < c[0]+cam_w*c[3]
        if ob0 and not cc: v=OBST
        elif cc: v=FLOOR; camclr[jj,ii]=True
        elif dr0: v=DROP
        elif c[0]>=1: v=FLOOR
        elif cam_min>0 and c[3]>=cam_min and c[2]==0: v=FLOOR; camonly[jj,ii]=True
        else: v=UNK
        g[jj,ii]=v
    nd=cv2.dilate(D.astype(np.uint8),np.ones((7,7)))>0
    g[camonly&nd]=UNK; camonly&=~nd
    for (i,j) in walk:
        ii,jj=i-i0,j-j0
        if 0<=ii<w and 0<=jj<h and g[jj,ii]==OBST: g[jj,ii]=FLOOR
    n,lab,st,_=cv2.connectedComponentsWithStats((g==OBST).astype(np.uint8),connectivity=8)
    for k in range(1,n):
        if st[k,4]<=3: g[lab==k]=SMALL
    return g,(bounds[0],bounds[2]),camonly,camclr
def frontiers(g,org,min_width=0.30):
    h,w=g.shape
    U=np.pad((g==UNK).astype(np.uint8),2,constant_values=1)
    cnt=cv2.boxFilter(U.astype(np.float32),-1,(5,5),normalize=False,borderType=cv2.BORDER_CONSTANT)[2:-2,2:-2]
    opn=(g==UNK)&(cnt>=13)
    cand=(g==FLOOR)|((g==UNK)&~opn)
    obn=cv2.dilate((g==OBST).astype(np.uint8),np.ones((3,3)))>0
    opn_pad=np.pad(opn.astype(np.uint8),1,constant_values=1)  # map edge counts as open
    adj=np.zeros_like(opn)
    for dj in (-1,0,1):
        for di in (-1,0,1):
            if (di,dj)!=(0,0): adj|=opn_pad[1+dj:1+dj+h,1+di:1+di+w]>0
    fr=cand&~obn&adj
    n,lab,st,cen=cv2.connectedComponentsWithStats(fr.astype(np.uint8),connectivity=8)
    out=[]
    for k in range(1,n):
        size=st[k,4]*SRES
        if size+1e-9<min_width: continue
        cx=org[0]+(cen[k][0]+.5)*SRES; cy=org[1]+(cen[k][1]+.5)*SRES
        out.append((size,cx,cy,k))
    return out,lab,fr,opn
