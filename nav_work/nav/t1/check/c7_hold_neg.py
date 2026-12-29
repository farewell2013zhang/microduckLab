"""c7: (a) hold: mode error at the still-drop frame vs 1/3/5 s later, and the truth's motion in that time;
(b) how often negative evidence can fire (unlocked, settled, not hold, active) and how often the true target was in that view."""
import json, math, sys, numpy as np
D="/Users/samsung-pc/MicroduckLab/nav_work/nav/t1/"
A=[];neg=dict(lostfr=0,fire=0,truth_in=0,holdfr=0)
for s in range(8,14):
    G=[json.loads(l) for l in open(D+f"x3_s{s}_t{s}.jsonl")]; E=[json.loads(l) for l in open(D+f"x3_s{s}_t{s}.est.jsonl")]
    T=np.array([g["t"] for g in G])
    for k,(g,e) in enumerate(zip(G,E)):
        if g["drop"]=="still" and e["active"]:
            row=[]
            for h in (0,1,3,5):
                kh=np.searchsorted(T,g["t"]+h)
                if kh>=len(G) or not E[kh]["hold"]: row.append((np.nan,np.nan)); continue
                tr=G[kh]["truth_tgt"]; m=E[kh]["mode"]; tr0=g["truth_tgt"]
                row.append((math.hypot(m[0]-tr[0],m[1]-tr[1]), math.hypot(tr0[0]-tr[0],tr0[1]-tr[1])))
            A.append(row)
        if e["active"] and g["obs"] is None:
            if e["hold"]: neg["holdfr"]+=1; continue
            neg["lostfr"]+=1
            if not g["locked"] and e["settled"]:
                neg["fire"]+=1; neg["truth_in"]+=g["in_view"]
A=np.array(A)
print("still-drops:",len(A))
for i,h in enumerate((0,1,3,5)):
    print(f"  +{h}s: mode err median {np.nanmedian(A[:,i,0]):.3f} p90 {np.nanpercentile(A[:,i,0],90):.3f}; truth moved since drop median {np.nanmedian(A[:,i,1]):.3f}")
print(f"unseen active frames: hold {neg['holdfr']}, not hold {neg['lostfr']}; negative evidence applied in {neg['fire']} ({neg['fire']/max(1,neg['lostfr']):.0%} of not-hold, {neg['fire']/(neg['lostfr']+neg['holdfr']):.0%} of all unseen); truth inside the view then {neg['truth_in']}")
