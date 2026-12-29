"""doorrange.py MC.jsonl...: node-anchored placement (true node start every 2 m, odometry x SCALE inside, like SLAM with
v15 scale), 5 cm cells with per-hit range kept. For obstacle cells (rule hits>=2, 2*hits>=floor) inside the right-room
doorway that are TRUE free (> 7.5 cm from true walls): hit range distribution, floor views, and the range at which floor
was seen. Compare with true-wall cells near the door (correct obstacles)."""
import json, sys, math, os, numpy as np
sys.path.insert(0,'/private/tmp/claude-502/-Users-samsung-pc-MicroduckLab/f76b1733-92d5-450d-b524-2eb5435ad915/scratchpad/nav/wt')
from truemap import R, X0, tdist
def tf(p,q): c,s=math.cos(p[2]),math.sin(p[2]); return [p[0]+c*q[0]-s*q[1], p[1]+s*q[0]+c*q[1]]
def rel(a,b):
    c,s=math.cos(a[2]),math.sin(a[2]); dx,dy=b[0]-a[0],b[1]-a[1]
    return [c*dx+s*dy,-s*dx+c*dy,(b[2]-a[2]+math.pi)%(2*math.pi)-math.pi]
def comp(a,b): q=tf(a,b[:2]); return [q[0],q[1],a[2]+b[2]]
SC={'L1':1.072,'L2':1.047,'L3':1.017}
def cells(f):
    K=SC[[k for k in SC if k in f][0]]; nodes=[]; node=None; trav=0; last=None; ntrav=-1e9; t=0
    for l in open(f):
        if not l.startswith('{"d_odom'): continue
        d=json.loads(l); m=d.get('mcl'); od=d['odom']
        if last is not None: trav+=math.hypot(od[0]-last[0],od[1]-last[1])
        last=od
        if trav-ntrav>=2.0: node=(od,d['truth'],{}); ntrav=trav; nodes.append(node)
        if not m: continue
        r=rel(node[0],od); r=[r[0]*K,r[1]*K,r[2]]
        if os.environ.get('A'): r=rel(node[1],d['truth'])
        for k,key in ((1,'zh'),(0,'zf')):
            for p in m[key]:
                q=tf(r,p); c=(math.floor(q[0]/R),math.floor(q[1]/R)); node[2].setdefault(c,[]).append((k,math.hypot(*p),d['truth'][:2],t))
        t+=1
    W={}
    for od,tru,cs in nodes:
        for (i,j),obs in cs.items():
            x,y=tf(tru,[(i+.5)*R,(j+.5)*R]); W.setdefault((math.floor((x-X0)/R),math.floor((y-X0)/R)),[]).extend(obs)
    return W
if __name__=='__main__':
  for f in sys.argv[1:]:
    W=cells(f); bad=[]; good=[]
    for (i,j),o in W.items():
        x=X0+(i+.5)*R; y=X0+(j+.5)*R
        if not (0.75<=x<=1.05 and 0.1<=y<=0.85): continue
        h=[r for k,r,_,_ in o if k==1]; fl=[r for k,r,_,_ in o if k==0]
        if len(h)>=2 and 2*len(h)>=len(fl):
            (bad if tdist(x,y)>0.075 else good).append((x,y,len(h),len(fl),np.median(h),min(h),min(fl) if fl else None))
    print(f.split('/')[-1], 'false door cells',len(bad))
    for b in sorted(bad): print('   x %.3f y %.3f hits %3d floor %3d | hit range med %.2f min %.2f | nearest floor view %s'%(b[0],b[1],b[2],b[3],b[4],b[5],'%.2f'%b[6] if b[6] else '-'))
    if good: g=np.array([b[4] for b in good]); print('   true-wall cells near door: %d, hit range median of medians %.2f'%(len(good),np.median(g)))
