import json,sys,math
f=sys.argv[1]; t0=float(sys.argv[2]); t1=float(sys.argv[3]); st=float(sys.argv[4]) if len(sys.argv)>4 else 0.25
w=lambda a:(a+math.pi)%(2*math.pi)-math.pi
last=-9
for l in open(f):
    r=json.loads(l); fo=r.get('follow')
    if not fo: continue
    t=r['sim_t']
    if t<t0 or t>t1 or t-last<st: continue
    last=t
    e=fo.get('est'); hd=fo.get('head',{})
    # truth target in odom frame bearing
    od=r['odom']; tb=w(od[2]+fo['brg_t'])
    eb=math.atan2(e['mode'][1]-od[1],e['mode'][0]-od[0]) if e else float('nan')
    ed=math.hypot(e['mode'][0]-od[0],e['mode'][1]-od[1]) if e else float('nan')
    print('%6.2f iv=%d lk=%d obs=%s brg_t=%+.2f d=%.2f spd=%.2f | est brg(body)=%+.2f d=%.2f sp=%.2f hold=%s vel=%s | aim(body)=%+.2f cmd=%+.2f j=%+.2f act=%s rsn=%s un=%.1f drop=%s vp=%s'%(t,fo['in_view'],fo['locked'],'Y' if fo['obs'] else '-',fo['brg_t'],fo['dist_t'],fo['spd_t'],w(eb-od[2]),ed,e['spread'] if e else -1,e['hold'] if e else None,e['vel'] if e else None,w(fo['aim']-od[2]) if fo.get('aim') is not None else float('nan'),hd.get('cmd',0),hd.get('j',0),fo.get('act'),fo.get('reason'),fo.get('unseen'),fo.get('drop'),fo.get('vp_h')))
