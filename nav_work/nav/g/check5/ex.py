import json,sys,numpy as np
run=sys.argv[1]
tx,ty,d=map(float,open(run+'.h2w').read().split(','));th=np.radians(d);c,s=np.cos(th),np.sin(th)
W=lambda p:(c*p[0]-s*p[1]+tx,s*p[0]+c*p[1]+ty)
for l in open(run+'.explore.jsonl'):
    e=json.loads(l)
    if 'target' in e:
        fr=[(round(W(f['centroid'])[0],2),round(W(f['centroid'])[1],2),f.get('reach',f.get('reachable'))) for f in e['frontiers']]
        print('G%d %s t=%.0f pose=(%.2f,%.2f) tgt=(%.2f,%.2f) tight=%s nunr=%s look=%s try=%s blk=%s nfr=%d'%(e['goal'],e['kind'],e['t'],*W(e['pose']),*W(e['target']),e['tight'],e['n_unreachable'],e['look_at'] and [round(v,2) for v in W(e['look_at'])],e['try'],[tuple(round(v,2) for v in W(b)) for b in e['blocked']],e['n_frontiers']))
    else:
        print('   -> %s %s tr=%s try_passed=%s %s'%(e['result'],e.get('s'),[round(v,2) for v in e['truth'][:2]],e.get('try_passed'),e.get('try_why')))
