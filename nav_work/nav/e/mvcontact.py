import json, sys, pickle, numpy as np
sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/vision-sim/debug/design_053')
from geom2d import sd
H='/Users/samsung-pc/MicroduckLab/vision-sim/debug/design_053/'
SH=pickle.load(open(H+'truth_shapes.pkl','rb'))
BX=np.array([[-0.048,-0.071],[0.075,-0.071],[0.075,0.071],[-0.048,0.071]])
run=sys.argv[1]
R=[json.loads(l) for l in open(run) if l.startswith('{"d_odom')]
M=[json.loads(l) for l in open(run[:-6]+'.mov.jsonl')]
mt=np.array([m.get('t',m.get('sim_t',0)) for m in M])
def body(tr):
    c,s=np.cos(tr[2]),np.sin(tr[2]); return np.array([[tr[0]+c*x-s*y,tr[1]+s*x+c*y] for x,y in BX])
prev=False; ev=[]
for k,r in enumerate(R):
    tr=r['truth']; ctr=np.array(tr[:2]); A=body(tr); best=(1,None)
    for n,P,mv in SH:
        if mv and np.hypot(*(P-ctr).T).min()<1.0:
            d=sd(A,P)
            if d<best[0]: best=(d,n)
    c=best[0]<0
    if c and not prev: ev.append([k,k,best[0],best[1]])
    if c: ev[-1][1]=k; ev[-1][2]=min(ev[-1][2],best[0])
    prev=c
print('mov keys',list(M[0].keys()), 'names', sorted(M[0]['movables'])[:12])
for a,b,d,n in ev:
    r=R[a]; print(f"t={r['t']:.1f}-{R[b]['t']:.1f} {n} depth {100*-d:.1f} cm mode {r['mode'].split()[0]} kind {r['nav'].get('kind') if isinstance(r['nav'],dict) else ''} truth {[round(v,2) for v in r['truth'][:2]]}")
