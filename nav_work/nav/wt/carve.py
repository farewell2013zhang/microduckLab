"""carve.py MC.jsonl SCALE: node-anchored placement (decomp.py B, rebinned) of d_odom-based points, odometry translation
times SCALE; obstacle rule hits>=2 and 2*hits >= floor + W*pass, where pass = ToF beams (from the trunk origin, no
height) that went THROUGH the cell and ended >= 10 cm beyond it. Prints thickness bands for W = 0, 0.5, 1, 2."""
import json, sys, math, numpy as np, cv2
from thick import D, WX, WY
f=sys.argv[1]; K=float(sys.argv[2]); R=0.05; X0=-5.0; N=200
def tf(p,q): c,s=math.cos(p[2]),math.sin(p[2]); return [p[0]+c*q[0]-s*q[1], p[1]+s*q[0]+c*q[1]]
def rel(a,b):
    c,s=math.cos(a[2]),math.sin(a[2]); dx,dy=b[0]-a[0],b[1]-a[1]
    return [c*dx+s*dy,-s*dx+c*dy,(b[2]-a[2]+math.pi)%(2*math.pi)-math.pi]
nodes=[]; trav=0; last=None; ntrav=-1e9
for l in open(f):
    if not l.startswith('{"d_odom'): continue
    d=json.loads(l); m=d.get('mcl'); od=d['d_odom']
    if last is not None: trav+=math.hypot(od[0]-last[0],od[1]-last[1])
    last=od
    if trav-ntrav>=2.0: nodes.append((od,d['truth'],{})); ntrav=trav
    if not m: continue
    nd=nodes[-1]; r=rel(nd[0],od); r=[r[0]*K,r[1]*K,r[2]]
    def add(q,k):
        e=nd[2].setdefault((math.floor(q[0]/R),math.floor(q[1]/R)),[0,0,0]); e[k]+=1
    for p in m['zf']: add(tf(r,p),0)
    for p in m['zh']:
        q=tf(r,p); add(q,1); L=math.hypot(*p); seen=set()
        for t in np.arange(0.15,L-0.10,0.025):
            u=tf(r,[p[0]*t/L,p[1]*t/L]); c=(math.floor(u[0]/R),math.floor(u[1]/R))
            if c not in seen: seen.add(c); e=nd[2].setdefault(c,[0,0,0]); e[2]+=1
M=np.zeros((3,N,N))
for od,tru,cells in nodes:
    for (i,j),e in cells.items():
        x,y=tf(tru,[(i+.5)*R,(j+.5)*R]); M[:,int((y-X0)/R),int((x-X0)/R)]+=e
ii=((WX-X0)/R).astype(int); jj=((WY-X0)/R).astype(int)
for W in (0,0.5,1,2):
    ob=(M[1]>=2)&(2*M[1]>=M[0]+W*M[2]); seen=(M[0]+M[1])>0
    cell=np.where(ob[jj,ii],1,np.where(seen[jj,ii],0,3)); s=cell!=3
    r=[f'{100*np.mean(cell[s&(D>=lo/100)&(D<(lo+5)/100)]==1):4.0f}' for lo in range(0,25,5)]
    print(f'{f.split("/")[-1]} scale {K} W {W}: '+' '.join(r))
# true obstacle outlines still covered: perimeter points (2 cm) with a map obstacle cell centre within 5 cm, among points
# whose 5 cm cell was seen; walls together, every small shape (area < 0.06 m2) by name
import pickle
SH=pickle.load(open('/Users/samsung-pc/MicroduckLab/vision-sim/debug/design_053/truth_shapes.pkl','rb'))
def perim(P):
    out=[]
    for k in range(len(P)):
        a,b=P[k],P[(k+1)%len(P)]; n=max(2,int(np.hypot(*(b-a))/0.02))
        out+= [a+(b-a)*t for t in np.linspace(0,1,n,endpoint=False)]
    return np.array(out)
def area(P): x,y=P[:,0],P[:,1]; return 0.5*abs(np.dot(x,np.roll(y,1))-np.dot(y,np.roll(x,1)))
small=[(n,P) for n,P,o in SH if area(P)<0.06]; big=[P for n,P,o in SH if area(P)>=0.06]
for W in (0,0.5,1):
    ob=(M[1]>=2)&(2*M[1]>=M[0]+W*M[2]); seen=(M[0]+M[1]+M[2])>0
    d=cv2.distanceTransform((~ob).astype(np.uint8),cv2.DIST_L2,5)*R
    def cov(P):
        q=perim(P); i=((q[:,0]-X0)/R).astype(int); j=((q[:,1]-X0)/R).astype(int); s=seen[j,i]
        return (d[j,i][s]<=0.05+R/2).mean() if s.sum()>3 else np.nan
    wb=np.nanmean([cov(P) for P in big]); sm=[(n,cov(P)) for n,P in small]
    print(f'  W {W}: big shapes outline covered {100*wb:.0f}%; small: '+', '.join(f'{n} {100*c:.0f}' for n,c in sm if not np.isnan(c)))
# drawing: W 0 | W 0.5 over the whole house, 1 px = 1 cm: truth grey, map obstacle green (<= 7.5 cm from truth) / red,
# small true shapes outlined blue
if len(sys.argv)>3:
    T=np.load('/Users/samsung-pc/MicroduckLab/vision-sim/debug/design_053/truth_map.npz'); occ=T['occ'].astype(bool); tr=float(T['res']); tx0=float(T['x0']); ty0=float(T['y0'])
    dtt=cv2.distanceTransform((~occ).astype(np.uint8),cv2.DIST_L2,5)*tr
    xa,xb,ya,yb=-4.1,4.1,-3.1,3.1; px=0.01; Wd=int((xb-xa)/px); Hd=int((yb-ya)/px)
    X,Y=np.meshgrid(xa+(np.arange(Wd)+.5)*px, yb-(np.arange(Hd)+.5)*px)
    ti=np.clip(((X-tx0)/tr).astype(int),0,occ.shape[1]-1); tj=np.clip(((Y-ty0)/tr).astype(int),0,occ.shape[0]-1)
    mi=((X-X0)/R).astype(int); mj=((Y-X0)/R).astype(int); ims=[]
    for W in (0,0.5):
        ob=(M[1]>=2)&(2*M[1]>=M[0]+W*M[2]); img=np.full((Hd,Wd,3),255,np.uint8); img[occ[tj,ti]]=(150,150,150)
        o=ob[mj,mi]; img[o&(dtt[tj,ti]<=0.075)]=(0,170,0); img[o&(dtt[tj,ti]>0.075)]=(0,0,230)
        for n,P in small:
            q=np.int32([[(x-xa)/px,(yb-y)/px] for x,y in P]); cv2.polylines(img,[q],True,(255,0,0),2)
        cv2.putText(img,f'{f.split("/")[-1]} W {W}',(10,30),0,1,(0,0,0),2); ims.append(img)
    cv2.imwrite(sys.argv[3],np.hstack(ims))
