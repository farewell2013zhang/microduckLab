import json,sys,numpy as np
f=sys.argv[1]
R=[json.loads(l) for l in open(f)]; R=[r for r in R if r.get('follow') and r['follow'].get('head')]
# find walk segment with steady cmd >= 3 s
segs=[];k=0
while k<len(R):
    a=R[k]['follow'].get('act')
    if a in ('Walk','Turn(1.0)','Turn(-1.0)'):
        j=k
        while j<len(R) and R[j]['follow'].get('act')==a and abs(R[j]['follow']['head']['cmd']-R[k]['follow']['head']['cmd'])<0.03: j+=1
        if R[j-1]['sim_t']-R[k]['sim_t']>2.5: segs.append((k,j,a))
        k=j
    else: k+=1
for k,j,a in segs[:4]:
    print('---',a)
    for r in R[k:j:2]:
        print('%.2f cmd %+.3f j %+.3f vx %.2f vyaw %+.2f'%(r['sim_t'],r['follow']['head']['cmd'],r['follow']['head']['j'],r['vx'],r['vyaw']))
