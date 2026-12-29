import json,sys,math,numpy as np
def tgt_odom(r):
    m=r['follow']['mover_w']; tr=r['truth']; od=r['odom']
    dx,dy=m[0]-tr[0],m[1]-tr[1]; c,s=math.cos(tr[2]),math.sin(tr[2]); bx,by=c*dx+s*dy,-s*dx+c*dy
    C,S=math.cos(od[2]),math.sin(od[2]); return od[0]+C*bx-S*by,od[1]+S*bx+C*by
for f in sys.argv[1:]:
    R=[json.loads(l) for l in open(f)]; R=[r for r in R if r.get('follow')]
    k=0
    while k<len(R):
        e=R[k]['follow'].get('est')
        if not(e and e.get('hold')): k+=1; continue
        j=k; empty=0; pres=0; npres=0; facing_t=0; rel=None; nfr=0; dmin=9
        while j<len(R) and (R[j]['follow'].get('est') or {}).get('hold'):
            fo=R[j]['follow']; e=fo['est']; dt=R[j+1]['sim_t']-R[j]['sim_t'] if j+1<len(R) else 0
            tx,ty=tgt_odom(R[j]); d=math.hypot(e['mode'][0]-tx,e['mode'][1]-ty)
            if d>0.5:
                empty+=dt; nfr+=1
                he=fo.get('hold_ev') or [0,0,0]
                if he[1]>0: npres+=1
            if fo.get('hold_rel'): rel=fo['hold_rel']
            j+=1
        end=R[min(j,len(R)-1)]['follow']
        how=rel or ('obs' if end.get('obs') else 'giveup' if end.get('gave_up') else 'other:'+str(end.get('kind')))
        print('%-10s t=%6.1f dur=%5.1f empty=%5.1f s, empty frames with ToF presence>0: %d/%d  end=%s'%(f.split('/')[-1][:9],R[k]['sim_t'],R[min(j,len(R)-1)]['sim_t']-R[k]['sim_t'],empty,npres,nfr,how))
        k=j+1
