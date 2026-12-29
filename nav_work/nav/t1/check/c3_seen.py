"""c3: break the 'seen' error down by hint type, ToF validity (|bearing to body| < 22.5 deg, the trunk ToF FOV) and distance."""
import json, math, sys, numpy as np
D="/Users/samsung-pc/MicroduckLab/nav_work/nav/t1/"
suf=sys.argv[1] if len(sys.argv)>1 else "est"
rows=[]
for s in range(8,14):
    G=[json.loads(l) for l in open(D+f"x3_s{s}_t{s}.jsonl")]; E=[json.loads(l) for l in open(D+f"x3_s{s}_t{s}.{suf}.jsonl")]
    for g,e in zip(G,E):
        o=g["obs"]
        if not o or o.get("wrong") or not e["active"]: continue
        tr=g["truth_tgt"]; em=math.hypot(e["mode"][0]-tr[0],e["mode"][1]-tr[1])
        od=g["odom"]; d=math.hypot(tr[0]-od[0],tr[1]-od[1])
        h="tof" if "tof" in o else "foot" if "foot" in o else "none"
        rows.append((h,em,d,abs(o["b"])))
a=np.array([(r[1],r[2],r[3]) for r in rows]); H=np.array([r[0] for r in rows])
print(f"seen frames {len(a)}  mode err median {np.median(a[:,0]):.3f} p90 {np.percentile(a[:,0],90):.3f}")
for h in ["tof","foot","none"]:
    m=H==h; print(f"  hint {h:5s}: {m.sum():5d} ({m.mean():.0%})  median {np.median(a[m,0]):.3f}  p90 {np.percentile(a[m,0],90):.3f}  median dist {np.median(a[m,1]):.2f}")
m=(H=="tof")&(a[:,2]>math.radians(22.5)); print(f"  ToF given although target outside the trunk ToF FOV (|b|>22.5deg): {m.sum()} of {(H=='tof').sum()}")
for lo,hi in [(0,1),(1,2),(2,3),(3,4),(4,9)]:
    m=(a[:,1]>=lo)&(a[:,1]<hi); 
    if m.sum(): print(f"  dist {lo}-{hi} m: {m.sum():5d} median {np.median(a[m,0]):.3f} p90 {np.percentile(a[m,0],90):.3f}")
