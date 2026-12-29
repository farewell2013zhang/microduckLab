"""rules.py MC.jsonl: node-anchored placement (true node start every 2 m, odometry x level scale inside = v15-like),
per 5 cm cell (rebinned like Slam::grid_rule) the obstacle and floor views with their ranges. Obstacle rules:
 base   hits>=2, 2*hits >= floor                                   (current)
 wN     weights w=min(1,(1/r)^N) per view (r in m), whit>=2*w(1m)... i.e. sum w_hit >= 2*min, 2*sum w_hit >= sum w_floor
 farX   hits beyond X m count only when the cell has no floor view
Prints door free width (inflated, cm), thickness 5-10/10-15/15-20 cm bands, big outline cover, small objects cover."""
import json, sys, math, pickle, numpy as np, cv2
sys.path.insert(0,'/private/tmp/claude-502/-Users-samsung-pc-MicroduckLab/f76b1733-92d5-450d-b524-2eb5435ad915/scratchpad/nav/wt')
from truemap import width
from thick import D, WX, WY
R=0.05; X0=-5.0; N=200
def tf(p,q): c,s=math.cos(p[2]),math.sin(p[2]); return [p[0]+c*q[0]-s*q[1], p[1]+s*q[0]+c*q[1]]
def rel(a,b):
    c,s=math.cos(a[2]),math.sin(a[2]); dx,dy=b[0]-a[0],b[1]-a[1]
    return [c*dx+s*dy,-s*dx+c*dy,(b[2]-a[2]+math.pi)%(2*math.pi)-math.pi]
SC={'L1':1.072,'L2':1.047,'L3':1.017}
f=sys.argv[1]; K=SC[[k for k in SC if k in f][0]]
nodes=[]; trav=0; last=None; ntrav=-1e9
for l in open(f):
    if not l.startswith('{"d_odom'): continue
    d=json.loads(l); m=d.get('mcl'); od=d['odom']
    if last is not None: trav+=math.hypot(od[0]-last[0],od[1]-last[1])
    last=od
    if trav-ntrav>=2.0: nodes.append((od,d['truth'],{})); ntrav=trav
    if not m: continue
    nd=nodes[-1]; r=rel(nd[0],od); r=[r[0]*K,r[1]*K,r[2]]
    for k,key in ((1,'zh'),(0,'zf')):
        for p in m[key]:
            q=tf(r,p); nd[2].setdefault((math.floor(q[0]/R),math.floor(q[1]/R)),([],[]))[k].append(math.hypot(*p))
Hr={}; Fr={}; NV={}
for od,tru,cells in nodes:
    for (i,j),(fl,h) in cells.items():
        x,y=tf(tru,[(i+.5)*R,(j+.5)*R]); c=(int((y-X0)/R),int((x-X0)/R))
        Fr.setdefault(c,[]).extend(fl); Hr.setdefault(c,[]).extend(h); NV.setdefault(c,[]).append((len(h),len(fl)))
keys=set(Hr)|set(Fr)
def grid(rule):
    ob=np.zeros((N,N),bool); seen=np.zeros((N,N),bool)
    for c in keys:
        h=np.array(Hr.get(c,[])); fl=np.array(Fr.get(c,[])); seen[c]=True
        ob[c]=rule(h,fl,NV.get(c,[]))
    return ob,seen
def W(n):
    def r(h,fl,nv=None):
        if len(h)<2: return False
        wh=np.minimum(1,(1/np.maximum(h,1e-3))**n).sum(); wf=np.minimum(1,(1/np.maximum(fl,1e-3))**n).sum()
        return wh>=2*min(1,1/1.0**n)*0.999 and 2*wh>=wf
    return r
def FAR(X):
    def r(h,fl,nv=None):
        hh=h if len(fl)==0 else h[h<=X]
        return len(hh)>=2 and 2*len(hh)>=len(fl)
    return r
def NODE(k,mh=2):
    def r(h,fl,nv):
        if len(h)<2 or 2*len(h)<len(fl) and False: pass
        o=sum(1 for a,b in nv if a>=mh and 2*a>=b); fr=sum(1 for a,b in nv if b>=1 and not (a>=mh and 2*a>=b))
        tot_ok=len(h)>=2 and 2*len(h)>=len(fl)
        return o>=1 and k*o>=fr if k else tot_ok
    return r
def NODE2(k):
    def r(h,fl,nv):
        o=sum(1 for a,b in nv if a>=1 and 2*a>=b); fr=sum(1 for a,b in nv if b>=1 and not (a>=1 and 2*a>=b))
        return len(h)>=2 and o>=1 and k*o>=fr
    return r
RULES=[('base',lambda h,fl,nv:len(h)>=2 and 2*len(h)>=len(fl)),('node1',NODE(1)),('node2',NODE(2)),('node1h1',NODE2(1)),('node2h1',NODE2(2))]
SH=pickle.load(open('/Users/samsung-pc/MicroduckLab/vision-sim/debug/design_053/truth_shapes.pkl','rb'))
def perim(P):
    out=[]
    for k in range(len(P)):
        a,b=P[k],P[(k+1)%len(P)]; n=max(2,int(np.hypot(*(b-a))/0.02))
        out+=[a+(b-a)*t for t in np.linspace(0,1,n,endpoint=False)]
    return np.array(out)
def area(P): x,y=P[:,0],P[:,1]; return 0.5*abs(np.dot(x,np.roll(y,1))-np.dot(y,np.roll(x,1)))
small=[(n,P) for n,P,o in SH if area(P)<0.06]; big=[P for n,P,o in SH if area(P)>=0.06]
ii=((WX-X0)/R).astype(int); jj=((WY-X0)/R).astype(int)
out={}
for name,rule in RULES:
    ob,seen=grid(rule)
    w=width(ob)
    cell=np.where(ob[jj,ii],1,np.where(seen[jj,ii],0,3)); s=cell!=3
    bands=[100*np.mean(cell[s&(D>=lo/100)&(D<(lo+5)/100)]==1) for lo in (5,10,15)]
    d=cv2.distanceTransform((~ob).astype(np.uint8),cv2.DIST_L2,5)*R
    def cov(P):
        q=perim(P); i=((q[:,0]-X0)/R).astype(int); j=((q[:,1]-X0)/R).astype(int); sv=seen[j,i]
        return (d[j,i][sv]<=0.05+R/2).mean() if sv.sum()>3 else np.nan
    wb=np.nanmean([cov(P) for P in big]); sm=[cov(P) for n,P in small]
    out[name]=dict(door=w[1]*100,raw=w[0]*100,bands=bands,big=100*wb,small=[None if np.isnan(x) else 100*x for x in sm])
print(json.dumps({'f':f.split('/')[-1],'small_names':[n for n,P in small],'r':out}))
