"""t13a/lockfeat13.py SUF: per-lock features of a T13a replay (12 tuning recordings) vs truth.
Lock classes: good = on the target in >= 50% of its first 6 tracked frames where scorable; bad = tracked and not on the
target in >= 80% of its first 6 tracked frames (fresh background lock). Per lock: net-frame evidence sequence
(epi mean on its blob ep0, blob measured, misses), frames wrong/on, truth speed at start.
Writes t13a/lockfeat_SUF.json; prints a short table of evidence by class."""
import sys, json, os, numpy as np
O = '/Users/samsung-pc/MicroduckLab/nav_work/nav/t13a'; R9 = '/Users/samsung-pc/MicroduckLab/nav_work/nav/t9/runs'
TAGS = [f'{a}_l_s{s}' for a in ('t9b', 't9f1', 't9f2', 't9f12') for s in (37, 39, 42)]
suf = sys.argv[1]
L = []
for tag in TAGS:
    fz = f'{O}/frames_{tag}_rp_{suf}_v.npz'
    if not os.path.exists(fz): continue
    Z = np.load(fz); trk, vis, on = Z['trk'], Z['vis'], Z['on']
    K = [json.loads(l) for l in open(f'{O}/out/{tag}.trk_rp_{suf}.jsonl')]
    T = np.load(f'{R9}/{tag}.truth.npz'); spd = T['speed']; still_s = T['still_s']
    n = len(trk); lid = np.array([k['id'] if k['st'] == 'track' else 0 for k in K[:n]])
    for l in np.unique(lid[lid > 0]):
        ix = np.nonzero(lid == l)[0]
        f6 = ix[:6]; onf = on[f6].mean(); wf = (trk & ~on)[f6].mean()
        cls = 'good' if onf >= 0.5 else ('bad' if wf >= 0.8 else 'mix')
        ev = []
        for i in ix:
            k = K[i]
            if not k['net']: continue
            ep = k.get('ep')
            ev.append([int(i - ix[0]), None if ep is None else ep[0], 0 if ep is None else ep[2], k['misses'], k['still'], k['hits']])
        L.append(dict(tag=tag, id=int(l), i0=int(ix[0]), n=len(ix), cls=cls, on=int(on[ix].sum()), wrong=int((trk & ~on)[ix].sum()),
                      vw=int((trk & vis & ~on)[ix].sum()), vis0=bool(vis[ix[0]]), spd0=float(spd[ix[0]]), path=K[ix[0]]['path'], ev=ev,
                      end=(K[ix[-1] + 1]['dr'] if ix[-1] + 1 < len(K) else None)))
json.dump(L, open(f'{O}/lockfeat_{suf}.json', 'w'))
cl = {c: [x for x in L if x['cls'] == c] for c in ('good', 'bad', 'mix')}
print(suf, {c: (len(v), sum(x['n'] for x in v), sum(x['vw'] for x in v), sum(x['on'] for x in v)) for c, v in cl.items()}, '(locks, frames, vis-wrong, on)')
for kk in (1, 2, 3, 4, 6):
    row = []
    for c in ('good', 'bad'):
        # mean epi over the first kk net frames with a measured blob; share measured
        e = []; m = []
        for x in cl[c]:
            ev = x['ev'][:kk]
            if not ev: continue
            vals = [a[1] for a in ev if a[1] is not None]
            e.append(np.mean(vals) if vals else 0.0); m.append(np.mean([a[2] > 0 for a in ev]))
        e = np.array(e); row.append(f"{c}: n={len(e)} epi p25/50/75 {np.percentile(e,25):.2f}/{np.median(e):.2f}/{np.percentile(e,75):.2f} meas {np.mean(m):.2f}")
    print(f'first {kk} net frames | ' + ' | '.join(row))
