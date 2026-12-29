import json,sys,numpy as np
rows=[]
for f in sys.argv[1:]:
    R=[json.loads(l) for l in open(f)]; R=[r for r in R if r.get('follow') and r['follow'].get('head')]
    t=np.array([r['sim_t'] for r in R]); C=np.array([r['follow']['head']['cmd'] for r in R]); J=np.array([r['follow']['head']['j'] for r in R])
    dC=np.maximum(np.abs(np.interp(t-0.6,t,C)-C),np.abs(np.interp(t-0.3,t,C)-C))
    for k,r in enumerate(R):
        if dC[k]>0.02: continue
        a=str(r['follow'].get('act'))
        mv = 'stand' if a in ('Stand','None') and abs(r['vx'])<0.01 and abs(r['vyaw'])<0.01 else 'moving'
        rows.append((C[k],J[k],mv))
for mv in ('stand','moving'):
    print(mv)
    for lo,hi in [(-1.5,-1.2),(-1.2,-0.8),(-0.8,-0.4),(-0.4,-0.1),(-0.1,0.1),(0.1,0.4),(0.4,0.8),(0.8,1.2),(1.2,1.5)]:
        e=np.array([j-c for c,j,m in rows if m==mv and lo<=c<hi])
        if len(e): print('  cmd in [%+.1f,%+.1f): n %5d  j-cmd mean %+.3f  sd %.3f'%(lo,hi,len(e),e.mean(),e.std()))
