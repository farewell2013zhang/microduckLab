import json,sys,math,numpy as np
d={}
for f in sys.argv[1:]:
    R=[json.loads(l) for l in open(f)]; R=[r for r in R if r.get('follow') and r['follow'].get('head')]
    t=np.array([r['sim_t'] for r in R]); C=np.array([r['follow']['head']['cmd'] for r in R]); J=np.array([r['follow']['head']['j'] for r in R])
    Cl=np.interp(t-0.25,t,C)  # command 0.25 s ago
    dC=np.abs(np.interp(t-0.6,t,C)-C)
    for k,r in enumerate(R):
        if dC[k]>0.03: continue  # command steady over the last 0.6 s
        a=r['follow'].get('act') or r['follow'].get('kind'); a=str(a)[:4]
        d.setdefault(a,[]).append(J[k]-C[k])
for a,v in sorted(d.items()):
    v=np.array(v); print('%-6s n %5d  j-cmd (steady cmd) mean %+.3f  |.| med %.3f p90 %.3f p99 %.3f'%(a,len(v),v.mean(),np.median(abs(v)),np.percentile(abs(v),90),np.percentile(abs(v),99)))
