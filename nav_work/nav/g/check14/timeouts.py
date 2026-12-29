"""timeouts.py TAG...: every timed-out goal on seeds 8-13: route length at start and at the end (was the robot still getting closer?)."""
import json, sys, numpy as np
for tag in sys.argv[1:]:
    n=0; prog=0
    for s in (8,10,12,9,11,13):
        run=f"{tag}_s{s}L3"
        R=[json.loads(l) for l in open(run+".jsonl") if l.startswith('{"d_odom')]
        E=[json.loads(l) for l in open(run+".explore.jsonl")]
        t0=R[0]["sim_t"]; ts=np.array([r["sim_t"]-t0 for r in R])
        st={e["goal"]:e for e in E if "target" in e}
        for i,e in enumerate(E):
            if e.get("result")!="timeout": continue
            s0=st[e["goal"]]; k0=np.searchsorted(ts,s0["t"]+1.0)
            nxt=[x["t"] for x in E[i+1:] if "target" in x]; t1=nxt[0] if nxt else ts[-1]
            k1=np.searchsorted(ts,t1-0.5)
            a=[R[j]["route_len"] for j in range(k0,min(k0+30,len(R))) if R[j].get("route_len")]
            b=[R[j]["route_len"] for j in range(max(k1-30,0),k1) if R[j].get("route_len")]
            a=a[0] if a else None; b=b[-1] if b else None
            n+=1; prog+= (a is not None and b is not None and b<a-1.0)
            print(run,"goal",e["goal"],s0["kind"],"route start",None if a is None else round(a,1),"end",None if b is None else round(b,1))
    print(tag,"timeouts",n,"still >1 m closer at the end",prog)
