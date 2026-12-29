"""doorw.py RUN...: width left in the right-room doorway (true gap x 0.80-1.00, y 0.18-0.76) in the final SLAM map put
into the world with RUN.h2w. Per column x, longest run along y in [-0.1,1.05] with no map obstacle (raw), and with no cell
inside the route inflation (0.13 m + half cell); min over the columns. Also: share of the gap still unknown."""
import json, sys, numpy as np, cv2
def edt(m): return cv2.distanceTransform(m.astype(np.uint8), cv2.DIST_L2, 5)
def run_len(b):
    best=cur=0
    for v in b:
        cur=cur+1 if v else 0; best=max(best,cur)
    return best
for run in sys.argv[1:]:
    hx,hy,hd=map(float,open(run.replace('.jsonl','.h2w')).read().split(',')); c,s=np.cos(np.radians(hd)),np.sin(np.radians(hd))
    b=open(run+'.slam.grid','rb').read(); nl=b.index(b'\n'); h=json.loads(b[:nl]); g=np.frombuffer(b[nl+1:],np.uint8).reshape(h['h'],h['w'])
    dob=edt(g!=1)*h['res']
    px=0.01; xs=np.arange(0.80,1.001,px); ys=np.arange(-0.10,1.05,px)
    X,Y=np.meshgrid(xs,ys)
    mx=c*(X-hx)+s*(Y-hy); my=-s*(X-hx)+c*(Y-hy)
    mi=np.floor((mx-h['x0'])/h['res']).astype(int); mj=np.floor((my-h['y0'])/h['res']).astype(int)
    mok=(mi>=0)&(mj>=0)&(mi<h['w'])&(mj<h['h'])
    cell=np.full(X.shape,3); cell[mok]=g[mj[mok],mi[mok]]
    d=np.full(X.shape,9.0); d[mok]=dob[mj[mok],mi[mok]]
    raw=min(run_len(cell[:,k]!=1) for k in range(len(xs)))*px
    inf=min(run_len((cell[:,k]!=1)&(d[:,k]>=0.13+h['res']/2)) for k in range(len(xs)))*px
    gap=(Y>=0.18)&(Y<=0.76)
    print(f'{run}: free width raw {raw*100:.0f} cm, after inflation {inf*100:.0f} cm, gap unknown {np.mean(cell[gap]==3)*100:.0f}%, h2w {hd:+.1f} deg')
