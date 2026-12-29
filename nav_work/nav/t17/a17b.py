"""t17/a17b.py DIR SUF: lock-level AUC of row cues (first K net frames) right vs wrong, per lock kind."""
import sys, json, numpy as np
N = '/Users/samsung-pc/MicroduckLab/nav_work/nav'
RECS = [f'{a}_l_s{s}' for a in ('t9b', 't9f1', 't9f2', 't9f12') for s in (37, 39, 42)]
D, suf = sys.argv[1], sys.argv[2]; K = int(sys.argv[3]) if len(sys.argv) > 3 else 3
def auc(p, n):
    p = np.asarray([x for x in p if x is not None], float); n = np.asarray([x for x in n if x is not None], float)
    if len(p) == 0 or len(n) == 0: return float('nan')
    return float(((p[:, None] > n[None]).sum() + 0.5 * (p[:, None] == n[None]).sum()) / (len(p) * len(n)))
locks = []
for r in RECS:
    L = [json.loads(l) for l in open(f'{N}/{D}/out/{r}.trk_rp_{suf}.jsonl')]
    Z = np.load(f'{N}/{D}/frames_{r}_rp_{suf}_v.npz'); on, vis = Z['on'], Z['vis']
    cur = None; prev_t = False; prev_p = ''
    for i, x in enumerate(L[:len(on)]):
        tr = x['tr'] or []; t = x['st'] == 'track' and 'hold' not in tr
        if t and (not prev_t or x['path'] != prev_p):
            if cur: locks.append(cur)
            cur = dict(kind=tr[3] if len(tr) > 3 and tr[3] in ('chain', 'mem') else 'net', fr=[], ep=[], r=r, i=i, uv=[])
        if t:
            cur['fr'].append(i)
            if x['net'] and x['ep'] and len(cur['ep']) < K: cur['ep'].append(x['ep']); cur['uv'].append((x['u'], x['v']))
        elif cur: locks.append(cur); cur = None
        prev_t = t; prev_p = x['path'] if t else ''
    if cur: locks.append(cur)
    for c in locks:
        if c['r'] == r and 'y' not in c:
            f = np.array(c['fr'][:30]); c['y'] = float(on[f].mean()) >= 0.5; c['inv'] = float(vis[f].mean()) < 0.5; c['n'] = len(c['fr'])
def feats(c):
    E = c['ep']; g = lambda j: [e[j] for e in E if e[j] is not None]
    e0 = g(0); e1 = g(1); cov = [e[2] / e[3] for e in E if e[3]]
    return dict(e0m=np.mean(e0) if e0 else None, e0min=min(e0) if e0 else None, e1m=np.mean(e1) if e1 else None, e1min=min(e1) if e1 else None,
                cov=np.mean(cov) if cov else None, area=np.mean([e[3] for e in E]) if E else None, nstr=sum(1 for x in e0 if x >= 4))
for kind in ('net', 'chain', 'mem', 'all'):
    S = [c for c in locks if kind == 'all' or c['kind'] == kind]
    P_ = [c for c in S if c['y']]; Nn = [c for c in S if not c['y']]
    fp = [feats(c) for c in P_]; fn = [feats(c) for c in Nn]
    print(f"{kind:5s} locks {len(S)} right {len(P_)} wrong {len(Nn)} (inv {sum(c['inv'] for c in Nn)}) frames right {sum(c['n'] for c in P_)} wrong {sum(c['n'] for c in Nn)} | " +
          ' '.join(f"{k} {auc([f[k] for f in fp], [f[k] for f in fn]):.2f}" for k in fp[0]) if fp and fn else kind)
json.dump([dict(r=c['r'], i=c['i'], kind=c['kind'], y=bool(c['y']), inv=bool(c['inv']), n=c['n'], **{k: (None if v is None else float(v)) for k, v in feats(c).items()}) for c in locks], open(f'{N}/t17/locks_{suf}.json', 'w'))
