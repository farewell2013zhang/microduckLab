import json,sys,math
f=sys.argv[1]; t0=float(sys.argv[2]); t1=float(sys.argv[3])
last=0
for l in open(f):
    r=json.loads(l); fo=r.get('follow') or {}
    t=r['sim_t']
    if not(t0<t<t1) or t-last<1: continue
    e=fo.get('est'); z=r.get('tofz')
    if not e or not z: continue
    last=t
    od=r['odom']; dx,dy=e['mode'][0]-od[0],e['mode'][1]-od[1]; c,s=math.cos(od[2]),math.sin(od[2])
    sx,sy=c*dx+s*dy,-s*dx+c*dy
    near=[p for p in z['zh'] if math.hypot(p[0]-sx,p[1]-sy)<0.3]
    nf=[p for p in z['zf'] if math.hypot(p[0]-sx,p[1]-sy)<0.3]
    print(round(t,1),'spot body (%.2f,%.2f)'%(sx,sy),'hold_ev',fo.get('hold_ev'),'logged hits(h>2cm) within .3 m:',len(near),'floor within .3:',len(nf), near[:4])
