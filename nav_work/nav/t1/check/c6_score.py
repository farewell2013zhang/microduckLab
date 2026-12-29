"""c6: score2-equivalent for variants: GENPAT ESTPAT with {s}. Also seen split by hint, and prediction at 1 s / 2 s."""
import sys, json, math, numpy as np
gp, ep, name = sys.argv[1], sys.argv[2], sys.argv[3]
res={}; pred={1:[],2:[],5:[]}
for s in range(8,14):
    G=[json.loads(l) for l in open(gp.format(s=s))]; E=[json.loads(l) for l in open(ep.format(s=s))]
    T=np.array([g["t"] for g in G]); TX=np.array([g["truth_tgt"] for g in G])
    last=lastt=None
    for k,(g,e) in enumerate(zip(G,E)):
        tr=g["truth_tgt"]
        if g["obs"] and not g["obs"].get("wrong"): last,lastt=tr,g["t"]
        if not e["active"]: continue
        em=math.hypot(e["mode"][0]-tr[0],e["mode"][1]-tr[1])
        if g["obs"]:
            kk="wrong" if g["obs"].get("wrong") else "seen"
            res.setdefault(kk,[]).append((em,np.nan))
            if kk=="seen":
                for h in pred:
                    kh=np.searchsorted(T,g["t"]+h)
                    if kh<len(T) and abs(T[kh]-g["t"]-h)<0.15:
                        m=np.array(e["mode"]);v=np.array(e["vel"]); pred[h].append((np.linalg.norm(m-TX[kh]),np.linalg.norm(m+v*h-TX[kh])))
            continue
        if last is None: continue
        dt=g["t"]-lastt; b="<5s" if dt<5 else "5-15s" if dt<15 else "15-60s" if dt<60 else ">60s"
        res.setdefault(("hold " if e["hold"] else "lost ")+b,[]).append((em,math.hypot(last[0]-tr[0],last[1]-tr[1])))
out=[name]
for k in ["seen","wrong","hold <5s","hold 5-15s","lost <5s","lost 5-15s","lost 15-60s"]:
    a=np.array(res.get(k,[(np.nan,np.nan)]))
    out.append(f"{k} {np.median(a[:,0]):.2f}" + ("" if k in("seen","wrong") else f"/{np.nanmedian(a[:,1]):.2f}"))
out.append("pred1 %.2f/%.2f pred2 %.2f/%.2f pred5 %.2f/%.2f"%tuple(x for h in pred for x in np.median(np.array(pred[h]),axis=0)))
print(" | ".join(out))
