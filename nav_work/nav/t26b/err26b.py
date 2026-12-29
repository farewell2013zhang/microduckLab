"""t22/err22.py ARM NETNAME [ARM NETNAME ...]: design 055 T22 error breakdown per tracked arm (offline replay of the 12 tuning recs, TRUTH=v19).
Wrong-lock frames W = tracked & not on target (all frames, = AW). Class per frame, in order:
  hold      row tr == ['hold'] (stopped-target hold kept the lock where the target was)       -> stopped-target class
  falseblob the lock id was born NOT on the target (net@ or mem@ birth on a non-target blob)  -> precision class
  slide     the lock id was born on the target and slid off                                   -> tracker class (not net)
Lost-kept frames L = target visible (v19 vis) and not on target. Class per frame, in order:
  stopped   target speed <= 0.1 m/s                                                           -> stopped-target class
  missed    target moving, no net detection of it in the last 3 net frames (net22 det)        -> recall class
  sparse    target moving, detected in only 1 of the last 3 net frames                        -> recall class (flicker)
  falseblob target moving and detected (>= 2 of last 3), but the tracker holds a lock born on a non-target blob -> precision class
  slide     ... holds a lock born on the target that slid off                                  -> tracker
  notlocked target moving and detected, no lock                                               -> tracker/trust (chain not formed)
Prints shares pooled over the 12 recs; writes t22/res/err_ARM.json."""
import sys, json, os, numpy as np
N = '/Users/samsung-pc/MicroduckLab/nav_work/nav'
TAGS = [f'{a}_l_s{s}' for a in ('t9b', 't9f1', 't9f2', 't9f12') for s in (37, 39, 42)]
pk = lambda *c: next(x for x in c if os.path.exists(x))
args = sys.argv[1:]
for arm, nn in zip(args[::2], args[1::2]):
    W = {}; L = {}; tot = {'W': 0, 'L': 0, 'vis': 0, 'trk': 0}; per = {}
    for tag in TAGS:
        fz = np.load(pk(f'{N}/t26b/sc/frames_{tag}_rp_{arm}_v19.npz', f'{N}/t24/sc/frames_{tag}_rp_{arm}_v19.npz', f'{N}/t22/sc/frames_{tag}_rp_{arm}_v19.npz', f'{N}/t19/truth/frames_{tag}_rp_{arm}_v19.npz'))
        trk, vis, on = fz['trk'], fz['vis'], fz['on']
        rows = [json.loads(l) for l in open(pk(f'{N}/t26b/out/{tag}.trk_rp_{arm}.jsonl', f'{N}/t26/out/{tag}.trk_rp_{arm}.jsonl', f'{N}/t24/out/{tag}.trk_rp_{arm}.jsonl', f'{N}/t22/out/{tag}.trk_rp_{arm}.jsonl', f'{N}/t19/out/{tag}.trk_rp_{arm}.jsonl'))]
        sp = np.load(f'{N}/t19/truth/{tag}.truth19.npz')['speed']
        nz = np.load(pk(f'{N}/t26b/res/net_{nn}_{tag}.npz', f'{N}/t24/res/net_{nn}_{tag}.npz', f'{N}/t22/res/net_{nn}_{tag}.npz'))
        n = len(trk); det3 = np.zeros(n, int); last = []
        dmap = dict(zip(nz['i'].tolist(), nz['det'].tolist())); ptr = []
        for i in range(n):
            if i in dmap: ptr.append(dmap[i]); ptr = ptr[-3:]
            det3[i] = sum(ptr)
        born = {}
        for i, r in enumerate(rows[:n]):
            if trk[i] and r['id'] not in born: born[r['id']] = bool(on[i])
        w = {}; l = {}; CW = np.array([''] * n, dtype=object); CL = np.array([''] * n, dtype=object)
        for i in range(n):
            r = rows[i]; lockcls = None
            if trk[i] and not on[i]:
                lockcls = 'hold' if r.get('tr') == ['hold'] else ('slide' if born.get(r['id']) else 'falseblob')
                w[lockcls] = w.get(lockcls, 0) + 1; CW[i] = lockcls
            if vis[i] and not on[i]:
                if sp[i] <= 0.1: c = 'stopped'
                elif det3[i] == 0: c = 'missed'
                elif det3[i] == 1: c = 'sparse'
                elif lockcls in ('falseblob', 'hold'): c = 'falseblob'
                elif lockcls == 'slide': c = 'slide'
                else: c = 'notlocked'
                l[c] = l.get(c, 0) + 1; CL[i] = c
        for k, v in w.items(): W[k] = W.get(k, 0) + v
        for k, v in l.items(): L[k] = L.get(k, 0) + v
        tot['W'] += int((trk & ~on).sum()); tot['L'] += int((vis & ~on).sum()); tot['vis'] += int(vis.sum()); tot['trk'] += int(trk.sum())
        per[tag] = {'W': w, 'L': l}
        np.savez(f'{N}/t26b/res/cls_{arm}_{tag}.npz', W=CW.astype(str), L=CL.astype(str))
    json.dump({'W': W, 'L': L, 'tot': tot, 'per': per}, open(f'{N}/t26b/res/err_{arm}.json', 'w'))
    fw = lambda D, T: '  '.join(f'{k} {v} ({100*v/max(T,1):.1f}%)' for k, v in sorted(D.items(), key=lambda x: -x[1]))
    print(f"{arm:6s} net {nn}: wrong-lock frames {tot['W']} ({100*tot['W']/max(tot['trk'],1):.1f}% of tracked): {fw(W, tot['W'])}")
    print(f"{arm:6s} net {nn}: lost-kept frames {tot['L']} ({100*tot['L']/max(tot['vis'],1):.1f}% of visible): {fw(L, tot['L'])}")
