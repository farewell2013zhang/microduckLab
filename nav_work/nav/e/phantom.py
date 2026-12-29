"""phantom.py RUN.jsonl...: MCL-logged runs; ToF obstacle (zh) / floor (zf) points put into the world with the TRUE pose,
counted per 5 cm cell; cells the SLAM rule calls obstacle (hits>=2, 2*hits>=floor) that are > 7.5 cm from a true
obstacle = false. For false cells: share with floor==0, share of their hits from points < 0.4 m from the robot."""
import json, sys, math, numpy as np, cv2
from pathlib import Path
D = Path.home()/'MicroduckLab/vision-sim/debug/design_053'
T = np.load(D/'truth_map.npz'); occ=T['occ'].astype(np.uint8); tr=float(T['res']); tx0=float(T['x0']); ty0=float(T['y0'])
dt = cv2.distanceTransform((1-occ).astype(np.uint8), cv2.DIST_L2, 5)*tr
R=0.05
def tdist(x,y):
    i=int((x-tx0)/tr); j=int((y-ty0)/tr)
    return dt[j,i] if 0<=j<dt.shape[0] and 0<=i<dt.shape[1] else 0
for run in sys.argv[1:]:
    hit={}; near={}; flo={}; rngs=[]
    for l in open(run):
        d=json.loads(l); m=d.get('mcl')
        if not m: continue
        x,y,th=d['truth'][0],d['truth'][1],d['truth'][2]; c,s=math.cos(th),math.sin(th)
        for p in m['zh']:
            r=math.hypot(p[0],p[1]); rngs.append(r)
            k=(math.floor((x+c*p[0]-s*p[1])/R),math.floor((y+s*p[0]+c*p[1])/R))
            hit[k]=hit.get(k,0)+1
            if r<0.4: near[k]=near.get(k,0)+1
        for p in m['zf']:
            k=(math.floor((x+c*p[0]-s*p[1])/R),math.floor((y+s*p[0]+c*p[1])/R)); flo[k]=flo.get(k,0)+1
    obs=[k for k,h in hit.items() if h>=2 and 2*h>=flo.get(k,0)]
    false=[k for k in obs if tdist((k[0]+.5)*R,(k[1]+.5)*R)>0.075]
    f0=sum(flo.get(k,0)==0 for k in false); nh=sum(hit[k] for k in false); nn=sum(near.get(k,0) for k in false)
    rngs=np.array(rngs)
    print(f"{Path(run).name}: obstacle cells {len(obs)}, false {len(false)} ({100*len(false)/max(1,len(obs)):.0f}%); of false: floor==0 {100*f0/max(1,len(false)):.0f}%, hits from <0.4 m {100*nn/max(1,nh):.0f}%;  all zh points <0.4 m: {100*(rngs<0.4).mean():.1f}%")
