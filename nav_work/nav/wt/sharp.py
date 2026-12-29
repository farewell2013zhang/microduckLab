"""sharp.py MC.jsonl...: odometry scale from the ToF alone. Per 2 m node, the hit points put in the node frame with the
odometry translation x s, for s = 0.85..1.20; sharpness = number of distinct 2.5 cm cells the hits fill (a wrong scale
smears walls seen while walking toward them). Best s per node (only nodes whose best is clearly better than s=1 or
whose curve has a clear minimum), median over nodes vs the true factor (truth/d_odom displacement)."""
import json, sys, math, numpy as np
def tf(p,q): c,s=math.cos(p[2]),math.sin(p[2]); return [p[0]+c*q[0]-s*q[1], p[1]+s*q[0]+c*q[1]]
def rel(a,b):
    c,s=math.cos(a[2]),math.sin(a[2]); dx,dy=b[0]-a[0],b[1]-a[1]
    return [c*dx+s*dy,-s*dx+c*dy,(b[2]-a[2]+math.pi)%(2*math.pi)-math.pi]
S=np.arange(0.85,1.201,0.01)
for f in sys.argv[1:]:
    R=[json.loads(l) for l in open(f) if l.startswith('{"d_odom')]
    nodes=[]; cur=[]; trav=0; last=None; n0=None; tru=[]
    for r in R:
        od=r['d_odom']
        if last is not None: trav+=math.hypot(od[0]-last[0],od[1]-last[1])
        last=od
        if n0 is None or trav>=2.0:
            if cur: nodes.append(cur)
            cur=[]; n0=od; trav=0
        m=r.get('mcl')
        if m and m['zh']: cur.append((rel(n0,od),m['zh']))
    best=[]
    for nd in nodes:
        if len(nd)<20: continue
        cnt=[]
        for s in S:
            cells=set()
            for r,zh in nd:
                rr=[r[0]*s,r[1]*s,r[2]]
                for p in zh:
                    q=tf(rr,p); cells.add((math.floor(q[0]/0.025),math.floor(q[1]/0.025)))
            cnt.append(len(cells))
        cnt=np.array(cnt,float); k=int(np.argmin(cnt))
        if 0<k<len(S)-1 and cnt[k]<0.97*cnt.max(): best.append(S[k])
    # true factor: displacement truth / d_odom over 60-frame windows
    ro=[]
    for i in range(0,len(R)-60,30):
        a=rel(R[i]['d_odom'],R[i+60]['d_odom']); b=rel(R[i]['truth'],R[i+60]['truth'])
        if math.hypot(a[0],a[1])>0.25: ro.append(math.hypot(b[0],b[1])/math.hypot(a[0],a[1]))
    b=np.array(best)
    print(f"{f.split('/')[-1]}: nodes used {len(b)}/{len(nodes)}, scale median {np.median(b):.3f} (p25 {np.percentile(b,25):.3f} p75 {np.percentile(b,75):.3f}), true {np.median(ro):.3f}")
