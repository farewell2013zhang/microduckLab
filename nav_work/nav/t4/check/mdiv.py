import json,sys,numpy as np
def load(f):
    T=[];P=[]
    for l in open(f):
        r=json.loads(l); m=(r.get('movables') or {}).get('mover_geom')
        if m: T.append(r['sim_t']); P.append(m)
    return np.array(T),np.array(P)
a,b=sys.argv[1],sys.argv[2]
ta,pa=load(a); tb,pb=load(b)
for t in [20,30,40,60,80,100,150,200,300,400,500,600]:
    if t>ta[-1] or t>tb[-1]: break
    i=np.argmin(abs(ta-t)); j=np.argmin(abs(tb-t))
    print(t, np.round(pa[i],2), np.round(pb[j],2), 'diff %.2f m'%np.hypot(*(pa[i]-pb[j])))
