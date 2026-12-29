"""yawbin.py MC.jsonl...: truth pose per frame; ToF hits landing in true free space > 7.5 cm from any true obstacle
(stray hits), share of all hits, by |vyaw| command bin and by range bin. Also: best time shift (frames) of the truth pose
that minimises stray hits during turns."""
import json, sys, math, numpy as np
sys.path.insert(0,'/private/tmp/claude-502/-Users-samsung-pc-MicroduckLab/f76b1733-92d5-450d-b524-2eb5435ad915/scratchpad/nav/wt')
from truemap import tdist, dt, tx0, ty0, tr
import truemap
occ=truemap.occ
def free_far(wx,wy):
    i=int((wx-tx0)/tr); j=int((wy-ty0)/tr)
    if not (0<=j<occ.shape[0] and 0<=i<occ.shape[1]): return False
    return occ[j,i]==0 and dt[j,i]>0.075
yb=[0,0.05,0.3,0.6,2]; rb=[0,0.6,1.0,1.5,2.5,5]
S={}; 
for f in sys.argv[1:]:
    R=[json.loads(l) for l in open(f) if l.startswith('{"d_odom')]
    for sh in (0,-1,-2,-3,1):
        tot=np.zeros((4,5)); bad=np.zeros((4,5))
        for k,d in enumerate(R):
            m=d.get('mcl')
            if not m or not (0<=k+sh<len(R)): continue
            x,y,th=R[k+sh]['truth']; c,s=math.cos(th),math.sin(th); a=np.searchsorted(yb,abs(d['vyaw']),'right')-1
            for p in m['zh']:
                r=math.hypot(*p); b=np.searchsorted(rb,r,'right')-1
                wx,wy=x+c*p[0]-s*p[1],y+s*p[0]+c*p[1]
                tot[a,b]+=1; bad[a,b]+=free_far(wx,wy)
        S.setdefault(sh,[np.zeros((4,5)),np.zeros((4,5))]); S[sh][0]+=tot; S[sh][1]+=bad
for sh,(tot,bad) in S.items():
    print(f'shift {sh:+d} frames: stray % (rows |vyaw| {yb}, cols range {rb}); all {100*bad.sum()/tot.sum():.2f}%')
    for a in range(4):
        print('   ',' '.join(f'{100*bad[a,b]/max(1,tot[a,b]):5.1f}({int(tot[a,b]/1000):3d}k)' for b in range(5)))
