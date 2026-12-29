"""truemap.py RUN.jsonl...: step D (MCL-logged) runs; ToF obstacle (zh) and floor (zf) points put into the world with the
TRUE pose, 5 cm cells, SLAM rule (hits>=2, 2*hits>=floor). Right-room doorway (true gap x 0.80-1.00, y 0.18-0.76):
min over columns x of the longest obstacle-free run along y in [-0.1,1.05] (raw / after 0.13 m + half-cell inflation).
Also: hits that fall inside the true gap (true free space > 7.5 cm from walls): count, range, angle off the ToF axis."""
import json, sys, math, numpy as np, cv2
R=0.05; X0=-5.0; N=200
T=np.load('/Users/samsung-pc/MicroduckLab/vision-sim/debug/design_053/truth_map.npz'); occ=T['occ'].astype(np.uint8); tr=float(T['res']); tx0=float(T['x0']); ty0=float(T['y0'])
dt=cv2.distanceTransform((1-occ).astype(np.uint8),cv2.DIST_L2,5)*tr
def tdist(x,y):
    i=int((x-tx0)/tr); j=int((y-ty0)/tr); return dt[j,i] if 0<=j<dt.shape[0] and 0<=i<dt.shape[1] else 0
def width(ob):
    d=cv2.distanceTransform((~ob).astype(np.uint8),cv2.DIST_L2,5)*R
    xs=np.arange(0.80,1.001,0.01); ys=np.arange(-0.10,1.05,0.01); out=[]
    for blk in (ob, d<0.13+R/2):
        best=9
        for x in xs:
            col=[blk[int((y-X0)/R),int((x-X0)/R)] for y in ys]; m=cur=0
            for v in col: cur=0 if v else cur+1; m=max(m,cur)
            best=min(best,m*0.01)
        out.append(best)
    return out
def run_map(f):
    H=np.zeros((N,N),int); F=np.zeros((N,N),int); gap=[]
    for l in open(f):
        if not l.startswith('{"d_odom'): continue
        d=json.loads(l); m=d.get('mcl')
        if not m: continue
        x,y,th=d['truth']; c,s=math.cos(th),math.sin(th)
        for p in m['zh']:
            wx,wy=x+c*p[0]-s*p[1],y+s*p[0]+c*p[1]; H[int((wy-X0)/R),int((wx-X0)/R)]+=1
            if 0.80<=wx<=1.0 and 0.18<=wy<=0.76 and tdist(wx,wy)>0.075: gap.append((math.hypot(*p),math.degrees(math.atan2(p[1],p[0]))))
        for p in m['zf']:
            wx,wy=x+c*p[0]-s*p[1],y+s*p[0]+c*p[1]; F[int((wy-X0)/R),int((wx-X0)/R)]+=1
    return H,F,gap
if __name__=='__main__':
    for f in sys.argv[1:]:
        H,F,gap=run_map(f); ob=(H>=2)&(2*H>=F)
        w=width(ob); g=np.array(gap) if gap else np.zeros((0,2))
        print(f"{f}: door free raw {w[0]*100:.0f} cm, inflated {w[1]*100:.0f} cm; hits in gap {len(g)}"+(f", range median {np.median(g[:,0]):.2f} m, |angle| median {np.median(abs(g[:,1])):.0f} deg" if len(g) else ''))
