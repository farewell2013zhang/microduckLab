import sys, json, numpy as np, cv2; sys.path.insert(0,'.'); import grow45b as B
tag='t42v_l_s217'; ci=int(sys.argv[1]); N=B.N
K=np.array([[434.55844123,0,179.5],[0,434.55844123,319.5],[0,0,1]])
Z=np.load(f'{N}/diag45/out/{tag}.pose45.npz'); T=Z['sim_t']
r=next(json.loads(l) for l in open(f'out/{tag}.g45b.tc.jsonl') if json.loads(l)['ci']==ci)
ks=[x['k'] for x in r['rows']]; L2=B.Look2(K,{}); P=L2.P
for k in ks:
    rgb=cv2.cvtColor(cv2.imread(f'{N}/t34/runs/{tag}_frames/{k:06d}.jpg'),cv2.COLOR_BGR2RGB)
    L2.push(k,T[k],rgb,Z['Re'][k],Z['Ct'][k],ks[0])
    if len(L2.lags)<2: continue
    lo,hi,_=B.tile_rho(K,P,Z['Re'][k],Z['Ct'][k]); L2.ego(lo,hi)
x=r['rows'][-1]; ti,tj=int(x['cy']//16),int(x['cx']//16)
for L in L2.lags:
    e=L2.E[L]; d=e['d']; print(L, 'A',np.round(e['A'],2).tolist(), 'd at pt', np.round(2*d[ti,tj],2), 'd med all', np.round(2*np.median(d[L2.tested],0),2), 'near rows', np.round(2*np.median(d[ti-3:ti+4, :][L2.tested[ti-3:ti+4,:]],0),2))
# with true rotation
L2=B.Look2(K,{})
for k in ks:
    rgb=cv2.cvtColor(cv2.imread(f'{N}/t34/runs/{tag}_frames/{k:06d}.jpg'),cv2.COLOR_BGR2RGB)
    L2.push(k,T[k],rgb,Z['Rt'][k],Z['Ct'][k],ks[0])
    if len(L2.lags)<2: continue
    lo,hi,_=B.tile_rho(K,P,Z['Rt'][k],Z['Ct'][k]); L2.ego(lo,hi)
for L in L2.lags:
    e=L2.E[L]; d=e['d']; print('TRUE R',L, 'A',np.round(e['A'],2).tolist(), 'd at pt', np.round(2*d[ti,tj],2))
