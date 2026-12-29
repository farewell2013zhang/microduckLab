import json, sys, numpy as np
run=sys.argv[1]
b=open(run+'.slam.grid','rb').read(); nl=b.index(b'\n'); h=json.loads(b[:nl]); g=np.frombuffer(b[nl+1:],np.uint8).reshape(h['h'],h['w']).copy()
ps=[]
for l in open(run):
    d=json.loads(l); p=d['nav'].get('pose_h') if isinstance(d['nav'],dict) else None
    if p and (p[0] or p[1]): ps.append(p[:2])
n=0
for x,y in ps:
    i0=int(np.floor((x-h['x0'])/h['res'])); j0=int(np.floor((y-h['y0'])/h['res']))
    for dj in (-1,0,1):
        for di in (-1,0,1):
            i,j=i0+di,j0+dj
            if 0<=i<h['w'] and 0<=j<h['h'] and np.hypot(h['x0']+(i+.5)*h['res']-x,h['y0']+(j+.5)*h['res']-y)<=0.05+1e-9:
                n+=g[j,i]==1; g[j,i]=0
open(run+'.walk.grid','wb').write(b[:nl+1]+g.tobytes())
print(n, ps[-1][0], ps[-1][1])
WR=float(sys.argv[2]) if len(sys.argv)>2 else 0.05
m=np.zeros((h['h'],h['w']),np.uint8)
for x,y in ps:
    i0=int(np.floor((x-h['x0'])/h['res'])); j0=int(np.floor((y-h['y0'])/h['res']))
    for dj in range(-2,3):
        for di in range(-2,3):
            i,j=i0+di,j0+dj
            if 0<=i<h['w'] and 0<=j<h['h'] and np.hypot(h['x0']+(i+.5)*h['res']-x,h['y0']+(j+.5)*h['res']-y)<=WR+1e-9: m[j,i]=1
open(run+'.walkmask','wb').write(m.tobytes())
