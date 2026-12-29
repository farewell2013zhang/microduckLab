"""t12b/origin_12b.py RUNDIR FZDIR ARMS SEEDS: on-target visible frames by how their lock episode (lock id) began:
direct (first tracked frame of the episode is on target), hidden (target not visible at the start, later on), bg (started
on background with the target visible, later slid/moved onto it). Also number of episodes and on-frames per episode."""
import sys, json, numpy as np
RD, FZ = sys.argv[1:3]; ARMS = sys.argv[3].split(','); SEEDS = [int(x) for x in sys.argv[4].split(',')]
for arm in ARMS:
    tot = dict(direct=0, hidden=0, bg=0); neps = dict(direct=0, hidden=0, bg=0); epsany = 0; Vt = 0
    per = []
    for s in SEEDS:
        tag = f'{arm}_l_s{s}'; Z = np.load(f'{FZ}/frames_{tag}_live_v.npz'); trk, vis, on = Z['trk'], Z['vis'], Z['on']
        K = [json.loads(l) for l in open(f'{RD}/{tag}.trk_live.jsonl')][:len(trk)]
        ids = np.array([k.get('id', -1) if trk[i] else -1 for i, k in enumerate(K)])
        eps = {}
        for i in range(len(trk)):
            if ids[i] < 0: continue
            e = eps.setdefault(ids[i], dict(first=i, on=0))
            if on[i] and vis[i]: e['on'] += 1
        c = dict(direct=0, hidden=0, bg=0)
        for e in eps.values():
            i = e['first']; k = 'direct' if on[i] else ('hidden' if not vis[i] else 'bg')
            c[k] += e['on']; tot[k] += e['on']; neps[k] += 1
        epsany += len(eps); V = vis.sum(); Vt += V
        per.append(f"s{s}: V{V} " + ' '.join(f"{k} {100*v/V:.1f}" for k, v in c.items()))
    print(f"{arm}: pooled kept parts (% of visible frames {Vt}): " + ' '.join(f"{k} {100*v/Vt:.1f} ({neps[k]} eps)" for k, v in tot.items()) + f"  episodes {epsany}")
    print('   ' + ' | '.join(per))
