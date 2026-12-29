import json,sys,math,numpy as np
H=math.radians(13.1); w=lambda a:(a+math.pi)%(2*math.pi)-math.pi
for f in sys.argv[1:]:
    R=[json.loads(l) for l in open(f)]; R=[r for r in R if r.get('follow')]
    for k in range(1,len(R)):
        a,b=R[k-1]['follow'],R[k]['follow']
        if not(a['in_view'] and not b['in_view']) or b.get('kind')!='follow': continue
        j=k
        while j<len(R) and not R[j]['follow']['in_view']: j+=1
        du=R[min(j,len(R)-1)]['sim_t']-R[k]['sim_t']
        if du<10: continue
        t0=R[k]['sim_t']
        # world bearing rate of target from robot around onset
        def wb(r):
            m=r['follow']['mover_w']; return math.atan2(m[1]-r['truth'][1],m[0]-r['truth'][0])
        kk=[i for i in range(max(0,k-10),k+1)]
        rate=w(wb(R[k])-wb(R[kk[0]]))/max(1e-3,R[k]['sim_t']-R[kk[0]]['sim_t'])
        s=[]
        for dt in (0,0.5,1,2,3,5):
            i=min(range(k,min(j,len(R))),key=lambda i:abs(R[i]['sim_t']-t0-dt))
            fo=R[i]['follow']; hd=fo.get('head',{'j':0,'cmd':0})
            s.append('%+.2f/%+.2f/%+.2f %s'%(fo['brg_t'],hd['cmd'],hd['j'],(fo.get('act') or '')[:4]))
        hd=b.get('head',{'j':0,'cmd':0})
        print('%s t=%6.1f du=%5.1f d=%.2f spd=%.2f brgrate=%+.2f locked=%s | %s'%(f.split('/')[-1][:9],t0,du,b['dist_t'],b['spd_t'],rate,b['locked'],' ; '.join(s)))
