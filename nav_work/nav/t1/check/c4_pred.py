"""c4: prediction h s ahead for a seen target: mode + vel*h vs stay-put (mode) vs mode + finite-difference velocity (0.5 s).
Selection: right sighting at t, truth speed > 0.1 (A) or all right sightings (B, the robot does not know the truth speed)."""
import json, math, sys, numpy as np
D="/Users/samsung-pc/MicroduckLab/nav_work/nav/t1/"
suf=sys.argv[1] if len(sys.argv)>1 else "est"
R={h:{"A":[],"B":[]} for h in (0.5,1,2,3,5)}
for s in range(8,14):
    G=[json.loads(l) for l in open(D+f"x3_s{s}_t{s}.jsonl")]; E=[json.loads(l) for l in open(D+f"x3_s{s}_t{s}.{suf}.jsonl")]
    T=np.array([g["t"] for g in G]); TX=np.array([g["truth_tgt"] for g in G])
    for k,(g,e) in enumerate(zip(G,E)):
        o=g["obs"]
        if not o or o.get("wrong") or not e["active"]: continue
        m=np.array(e["mode"]); v=np.array(e["vel"])
        k0=np.searchsorted(T,g["t"]-0.5)
        fd=None
        if E[k0]["active"] and g["t"]-T[k0]>0.3: fd=(m-np.array(E[k0]["mode"]))/(g["t"]-T[k0])
        for h in R:
            kh=np.searchsorted(T,g["t"]+h)
            if kh>=len(T) or abs(T[kh]-g["t"]-h)>0.15: continue
            tr=TX[kh]
            row=(np.linalg.norm(m-tr),np.linalg.norm(m+v*h-tr),np.linalg.norm(m+fd*h-tr) if fd is not None else np.nan)
            R[h]["B"].append(row)
            if g["tgt_speed"]>0.1: R[h]["A"].append(row)
for sel in "AB":
    print("selection",sel, "(truth speed>0.1)" if sel=="A" else "(all right sightings)")
    for h in R:
        a=np.array(R[h][sel]); print(f"  h {h:3}: n {len(a):5d}  stay {np.median(a[:,0]):.2f}  mode+vel*h {np.median(a[:,1]):.2f}  mode+fd*h {np.nanmedian(a[:,2]):.2f}   (means {a[:,0].mean():.2f} {a[:,1].mean():.2f} {np.nanmean(a[:,2]):.2f})")
