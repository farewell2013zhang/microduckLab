import json,sys,numpy as np
run=sys.argv[1]; box=[float(v) for v in sys.argv[2].split(',')] if len(sys.argv)>2 else None
tx,ty,d=[float(v) for v in open(run+'.h2w').read().split(',')]; a=np.radians(d)
W=lambda p:(np.cos(a)*p[0]-np.sin(a)*p[1]+tx, np.sin(a)*p[0]+np.cos(a)*p[1]+ty)
inb=lambda q: box and box[0]<=q[0]<=box[1] and box[2]<=q[1]<=box[3]
E=[json.loads(l) for l in open(run+'.explore.jsonl')]
for e in E:
  if 'target' in e:
    tw=W(e['target'])
    fr=[(W(f['target']),W(f['centroid']),f['size'],f['score'],f['tight']) for f in e['frontiers']]
    fs=' '.join(f"[{x[0][0]:.2f},{x[0][1]:.2f} c{x[1][0]:.2f},{x[1][1]:.2f} s{x[2]:.2f} sc{x[3]:.1f}{' T' if x[4] else ''}{' *' if inb(x[1]) or inb(x[0]) else ''}]" for x in fr[:6])
    bl=[W(b) for b in e['blocked']]
    print(f"g{e['goal']:2d} t{e['t']:6.1f} {e['kind']:10s} tgt({tw[0]:.2f},{tw[1]:.2f}) nf{e['n_frontiers']} nu{e['n_unreachable']} look{e['look_at']} | {fs}")
  else:
    print(f"     -> {e['result']} {e.get('try_why','')} truth({e['truth'][0]:.2f},{e['truth'][1]:.2f}) s{e['s']:.0f}")
print('final blocked (world):',[tuple(round(v,2) for v in W(b)) for b in [x for x in E if 'blocked' in x][-1]['blocked']])
print('final blocked_tmp:',[x for x in E if 'blocked' in x][-1]['blocked_tmp'])
