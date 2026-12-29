import json,sys,math,numpy as np
H=math.radians(13.1); w=lambda a:(a+math.pi)%(2*math.pi)-math.pi
b=open('/Users/samsung-pc/MicroduckLab/nav_work/nav/t2/view_blockers.bin','rb').read(); nl=b.index(b'\n'); hd=json.loads(b[:nl]); C=np.frombuffer(b[nl+1:],np.uint8).reshape(hd['h'],hd['w'])
def blocked(a,q):
    n=int(max(abs(q[0]-a[0]),abs(q[1]-a[1]))/(hd['res']*0.5))+1
    for k in range(1,n):
        f=k/n; i=int((a[0]+f*(q[0]-a[0])-hd['x0'])/hd['res']); j=int((a[1]+f*(q[1]-a[1])-hd['y0'])/hd['res'])
        if 0<=i<hd['w'] and 0<=j<hd['h'] and C[j,i]: return True
    return False
c={}; n=0; nb=0; ntot=0
for f in sys.argv[1:]:
    R=[json.loads(l) for l in open(f)]; R=[r for r in R if r.get('follow')]
    head=any('head' in r['follow'] for r in R)
    t=np.array([r['sim_t'] for r in R]); idx=np.searchsorted(t,t+1.0)
    for k,r in enumerate(R):
        fo=r['follow']
        if fo.get('kind')=='follow' and fo.get('mover_w') and k%5==0:
            ntot+=1; nb+=blocked(r['truth'][:2],fo['mover_w'])
        if not(fo['in_view'] and fo.get('kind')=='follow' and fo['spd_t']>0.2) or idx[k]>=len(R): continue
        n+=1; B=R[idx[k]]
        b2=B['follow']
        if b2['in_view']: key='still in view'
        elif blocked(B['truth'][:2],b2['mover_w']): key='blocked'
        else:
            hj=(b2.get('head') or {'j':0,'cmd':0}); bb=b2['brg_t']
            if abs(bb)>(1.40 if head else 0)+H: key='beyond reach'
            elif not head: key='?'
            elif abs(w(bb-hj['cmd']))<=H: key='head lag'
            elif abs(hj['cmd'])>=1.39: key='cmd at limit'
            else: key='cmd wrong'
        c[key]=c.get(key,0)+1
print('frames',n,' blocked share of all follow time %.1f%%'%(100*nb/ntot))
for k,v in sorted(c.items(),key=lambda x:-x[1]): print('  %5.1f%% %s'%(100*v/n,k))
