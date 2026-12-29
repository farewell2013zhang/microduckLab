import json,sys,numpy as np
f=sys.argv[1]
T=[];J=[];C=[];K=[];A=[];OY=[];TY=[]
for l in open(f):
    r=json.loads(l); fo=r.get('follow')
    if not fo or 'head' not in fo: continue
    T.append(r['sim_t0']); J.append(fo['head']['j']); C.append(fo['head']['cmd']); K.append(fo.get('act')); OY.append(r['odom'][2]); TY.append(r['truth'][2])
T=np.array(T);J=np.array(J);C=np.array(C)
dt=np.diff(T); print('frames',len(T),'dt median',np.median(dt),'p90',np.percentile(dt,90),'max',dt.max())
print('j range',J.min(),J.max(),' cmd range',C.min(),C.max())
# lag via xcorr
best=None
for lag in range(0,40):
    e=np.abs(J[lag:]-C[:len(C)-lag]); m=np.mean(e)
    if best is None or m<best[1]: best=(lag,m)
print('best lag frames',best, 'in s', best[0]*np.median(dt))
print('corr', np.corrcoef(J,C)[0,1])
# sample print
for i in range(0,len(T),max(1,len(T)//40)):
    print(round(T[i],1),C[i],J[i],K[i])
