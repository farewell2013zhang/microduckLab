import json,sys,math,numpy as np
w=lambda a:(a+math.pi)%(2*math.pi)-math.pi
def tgt_odom(r):
    m=r['follow']['mover_w']; tr=r['truth']; od=r['odom']
    dx,dy=m[0]-tr[0],m[1]-tr[1]; c,s=math.cos(tr[2]),math.sin(tr[2]); bx,by=c*dx+s*dy,-s*dx+c*dy
    C,S=math.cos(od[2]),math.sin(od[2]); return od[0]+C*bx-S*by,od[1]+S*bx+C*by
tot=dict(holds=0,rel_tof=0,rel_cam=0,false_rel=0,empty_hold_s=0.0,true_hold_s=0.0,end_reacq=0,end_other=0)
for f in sys.argv[1:]:
    R=[json.loads(l) for l in open(f)]; R=[r for r in R if r.get('follow')]
    inh=False; t_start=0
    for k,r in enumerate(R):
        fo=r['follow']; e=fo.get('est'); h=bool(e and e.get('hold'))
        dt=R[k+1]['sim_t']-r['sim_t'] if k+1<len(R) else 0
        if h:
            if not inh: tot['holds']+=1; inh=True
            if fo.get('mover_w'):
                tx,ty=tgt_odom(r); d=math.hypot(e['mode'][0]-tx,e['mode'][1]-ty)
                if d>0.5: tot['empty_hold_s']+=dt
                else: tot['true_hold_s']+=dt
        if fo.get('hold_rel'):
            tot['rel_'+fo['hold_rel']]+=1
            tx,ty=tgt_odom(r); d=math.hypot(e['mode'][0]-tx,e['mode'][1]-ty)
            if d<0.5: tot['false_rel']+=1; print('  FALSE release',f.split('/')[-1],r['sim_t'],fo['hold_rel'],'target %.2f m from spot'%d, 'spd',fo['spd_t'])
        if inh and not h:
            inh=False
    # note
print(tot)
