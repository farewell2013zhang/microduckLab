import sys; sys.path.insert(0,'check')
from recon import *
run=sys.argv[1]; box=[float(v) for v in sys.argv[2].split(',')]
R,F=load(run)
from collections import defaultdict
byg=defaultdict(lambda:[0,0,None,None])
cells=defaultdict(set)
for (t,tr,z,g,m,nv) in R:
    if not z: continue
    c,s=np.cos(tr[2]),np.sin(tr[2]); n=0
    for x,y in z.get('zf',[]):
        X,Y=tr[0]+c*x-s*y,tr[1]+s*x+c*y
        if box[0]<=X<=box[1] and box[2]<=Y<=box[3]: n+=1; cells[g].add(key(X,Y))
    if n:
        b=byg[g]; b[0]+=1; b[1]+=n
        if b[2] is None: b[2]=(round(t,1),[round(v,2) for v in tr[:2]]+[round(np.degrees(tr[2]))])
        b[3]=(round(t,1),[round(v,2) for v in tr[:2]]+[round(np.degrees(tr[2]))])
tot=set()
for g in sorted(byg):
    tot|=cells[g]; print(f"goal {g}: frames {byg[g][0]} zf pts {byg[g][1]} new cells -> cum {len(tot)}  first {byg[g][2]} last {byg[g][3]}")
