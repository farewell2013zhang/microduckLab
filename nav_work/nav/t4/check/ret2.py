import json,sys,math,numpy as np
H=math.radians(13.1); w=lambda a:(a+math.pi)%(2*math.pi)-math.pi
c={}; n=0
for f in sys.argv[1:]:
    R=[json.loads(l) for l in open(f)]; R=[r for r in R if r.get('follow')]
    head=any('head' in r['follow'] for r in R)
    t=np.array([r['sim_t'] for r in R])
    idx=np.searchsorted(t,t+1.0)
    for k,r in enumerate(R):
        fo=r['follow']
        if not(fo['in_view'] and fo.get('kind')=='follow' and fo['spd_t']>0.2) or idx[k]>=len(R): continue
        n+=1
        b=R[idx[k]]['follow']
        if b['in_view']: key='still in view'
        else:
            hd=b.get('head') or {'j':0,'cmd':0}
            bb=b['brg_t']
            if abs(w(bb-hd['j']))<=H: key='blocked/far'
            elif abs(bb)>(1.40 if head else 0)+H: key='beyond head reach'
            elif head and abs(w(bb-hd['cmd']))<=H: key='cmd ok, head lag'
            elif head and abs(hd['cmd'])>=1.39: key='cmd at limit'
            elif head: key='cmd wrong'
            else: key='?'
            # was the tracker locked at +1s and dist
            key+=' | d<1m' if b['dist_t']<1 else ' | d>=1m'
        c[key]=c.get(key,0)+1
print('frames',n)
for k,v in sorted(c.items(),key=lambda x:-x[1]): print('  %5.1f%% %s'%(100*v/n,k))
