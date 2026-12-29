"""c5: variant tracker files (original gen files untouched) -> check/out/{var}_s{s}.jsonl
lag:  pose_h paired with the odometry it was computed from (record k takes pose_h of record k+1)
tof:  ToF hint only when the target is inside the trunk ToF FOV (|b| < 22.5 deg); else foot rule (d < 4 m, 70 %, sd 0.1 d)
b2:   bearing sd 2 deg (design 055 section 6) instead of 1 deg
real: lag + tof + b2"""
import json, math, numpy as np
D="/Users/samsung-pc/MicroduckLab/nav_work/nav/t1/"
for s in range(8,14):
    G=[json.loads(l) for l in open(D+f"x3_s{s}_t{s}.jsonl")]
    for var in ["lag","tof","b2","real"]:
        rng=np.random.default_rng(1000+s)
        out=open(D+f"check/out/{var}_s{s}.jsonl","w")
        for k,g in enumerate(G):
            g=json.loads(json.dumps(g))
            if var in("lag","real") and k+1<len(G): g["pose_h"]=G[k+1]["pose_h"]
            o=g["obs"]
            if o and not o.get("wrong"):
                if var in("tof","real") and "tof" in o and abs(o["b"])>math.radians(22.5):
                    d=o["tof"][0]; del o["tof"]
                    if rng.random()<0.7: o["foot"]=[d*(1+rng.normal(0,0.1)),0.1*d]
                if var in("b2","real"): o["b"]+=rng.normal(0,math.radians(math.sqrt(3)))
            out.write(json.dumps(g)+"\n")
# empty grid (no walls, no line-of-sight limits)
for s in range(8,14):
    b=open(f"/Users/samsung-pc/MicroduckLab/nav_work/nav/g/x3_s{s}L3.jsonl.slam.grid","rb").read(); nl=b.index(b"\n")
    open(D+f"check/out/empty_s{s}.grid","wb").write(b[:nl+1]+bytes(len(b)-nl-1))
