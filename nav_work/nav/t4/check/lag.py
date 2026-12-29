import json,sys,math,numpy as np
H=math.radians(13.1); w=lambda a:(a+math.pi)%(2*math.pi)-math.pi
out={}
allr=[]
for f in sys.argv[1:]:
    R=[json.loads(l) for l in open(f)]; R=[r for r in R if r.get('follow')]
    t=np.array([r['sim_t'] for r in R]); idx=np.searchsorted(t,t+1.0); idm=np.searchsorted(t,t-0.5)
    wb=np.unwrap(np.array([math.atan2(r['follow']['mover_w'][1]-r['truth'][1],r['follow']['mover_w'][0]-r['truth'][0]) if r['follow'].get('mover_w') else 0 for r in R]))
    yaw=np.unwrap(np.array([r['truth'][2] for r in R]))
    for k,r in enumerate(R):
        fo=r['follow']
        if not(fo['in_view'] and fo.get('kind')=='follow' and fo['spd_t']>0.2) or idx[k]>=len(R): continue
        j=idx[k]; B=R[j]['follow']
        wr=(wb[j]-wb[k])/(t[j]-t[k])  # world bearing rate over next 1 s
        br=((wb[j]-yaw[j])-(wb[k]-yaw[k]))/(t[j]-t[k])
        hd=B['head']; bb=B['brg_t']
        if B['in_view']: key='in view'
        elif abs(w(bb-hd['j']))<=H: key='blocked'
        elif abs(bb)>1.40+H: key='beyond'
        elif abs(w(bb-hd['cmd']))<=H: key='head lag'
        else: key='cmd wrong'
        out.setdefault(key,[]).append((abs(wr),abs(br),B['dist_t'],abs(w(bb-hd['j'])),abs(w(bb-hd['cmd'])), B.get('act'), B['locked']))
for k,v in out.items():
    a=np.array([x[:5] for x in v])
    acts={}
    for x in v: acts[x[5]]=acts.get(x[5],0)+1
    print('%-10s n %4d | world brg rate med %.2f p90 %.2f | body-frame rate med %.2f | dist med %.2f | |brg-j| med %.2f | |brg-cmd| med %.2f | locked %.0f%% | acts %s'%(k,len(v),np.median(a[:,0]),np.percentile(a[:,0],90),np.median(a[:,1]),np.median(a[:,2]),np.median(a[:,3]),np.median(a[:,4]),100*np.mean([x[6] for x in v]),acts))
