import json,sys,math,numpy as np
H=math.radians(13.1); w=lambda a:(a+math.pi)%(2*math.pi)-math.pi
agg={}
for f in sys.argv[1:]:
    R=[json.loads(l) for l in open(f)]; R=[r for r in R if r.get('follow')]
    head=any('head' in r['follow'] for r in R)
    for k in range(1,len(R)):
        a,b=R[k-1]['follow'],R[k]['follow']
        if not(a['in_view'] and not b['in_view']) or b.get('kind')!='follow': continue
        j=k
        while j<len(R) and not R[j]['follow']['in_view']: j+=1
        du=R[min(j,len(R)-1)]['sim_t']-R[k]['sim_t']
        hd=b.get('head') or {'j':0.0,'cmd':0.0}
        # look 0.5 s ahead: did the loss persist and why
        bb=b['brg_t']; e=w(bb-hd['j'])
        if abs(e)<=H: why='blocked/far'
        elif abs(bb)>(1.40 if head else 0)+H: why='beyond reach (behind)'
        elif abs(w(bb-hd['cmd']))<=H: why='cmd ok, head lag'
        elif abs(hd['cmd'])>=1.39: why='cmd at limit'
        else: why='cmd wrong (aim)'
        dk='<1s' if du<1 else '1-10s' if du<10 else '>10s'
        key=(('T4 ' if head else 'T3 ')+why,dk)
        agg.setdefault(key,[]).append(du)
for k,v in sorted(agg.items()):
    print('%-32s %-6s n %4d  sum %6.0f s'%(k[0],k[1],len(v),sum(v)))
