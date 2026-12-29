"""t14/sum14.py BASE VAR...: extra T14 numbers per variant over the 12 tuning recordings (why14.py gives vw / kept / types):
all-wrong = tracked frames not on target incl. target invisible (background locks), time-to-lock = per target visibility
episode (>= 15 visible frames, gaps <= 5 merged) frames from its start to the first on-target tracked frame (median s, share
never locked), lock count, LW/HLD event counts (trk logs). Paired per recording vs BASE: vw%, kept. -> t14/sum14.json"""
import sys, json, re, numpy as np
O = '/Users/samsung-pc/MicroduckLab/nav_work/nav/t14'
RECS = [f'{a}_l_s{s}' for a in ('t9b', 't9f1', 't9f2', 't9f12') for s in (37, 39, 42)]
FPS = 15.0


def segs(b, merge=5):
    out = []; i = 0
    while i < len(b):
        if b[i]:
            j = i
            while j < len(b) and b[j]: j += 1
            if out and i - out[-1][1] <= merge: out[-1] = (out[-1][0], j)
            else: out.append((i, j))
            i = j
        else: i += 1
    return out


def one(v):
    R = {}
    for t in RECS:
        try: Z = np.load(f'{O}/frames_{t}_rp_{v}_v.npz')
        except FileNotFoundError: continue
        trk, on, vis = Z['trk'], Z['on'], Z['vis']
        ttl = []; never = 0
        for a, b in segs(vis):
            if b - a < 15: continue
            k = np.nonzero(trk[a:b] & on[a:b])[0]
            if len(k): ttl.append(int(k[0]))
            else: never += 1
        S = json.load(open(f'{O}/out/{t}.score_rp_{v}_v_h.json'))
        ev = {}
        try:
            for l in open(f'{O}/logs/trk_{t}_{v}.log'):
                if l.startswith('LWSTAT'):
                    ev = eval(l.split(' ', 1)[1])
        except FileNotFoundError: pass
        tv = int((trk & vis).sum())
        R[t] = dict(tv=tv, vw=int((trk & vis & ~on).sum()), wr=int((trk & ~on).sum()), trk=int(trk.sum()), on=int((trk & vis & on).sum()),
                    vis=int(vis.sum()), kept=S['h']['kept_vis_pct'], ttl=ttl, never=never, nep=len(ttl) + never,
                    locks=int((trk[1:] & ~trk[:-1]).sum()), ev=ev)
    return R


V = sys.argv[1:]; A = {v: one(v) for v in V}
fps = 30.0
for v in V:
    R = A[v]; s = lambda k: sum(r[k] for r in R.values())
    ttl = [x for r in R.values() for x in r['ttl']]; ev = {}
    for r in R.values():
        for k, x in r['ev'].items(): ev[k] = ev.get(k, 0) + x
    print(f"{v:6s} n={len(R)} vw {100*s('vw')/max(s('tv'),1):5.1f}%  on/vis {100*s('on')/max(s('vis'),1):5.1f}%  kept {np.mean([r['kept'] for r in R.values()]):5.1f}  "
          f"all-wrong {s('wr')} of trk {s('trk')} ({100*s('wr')/max(s('trk'),1):.1f}%)  locks {s('locks')}  ttl median {np.median(ttl)/fps if ttl else float('nan'):.2f} s "
          f"p75 {np.percentile(ttl,75)/fps if ttl else float('nan'):.2f} s never {s('never')}/{s('nep')}  ev {ev}")
b = V[0]
for v in V[1:]:
    com = [t for t in A[v] if t in A[b]]
    dv = [100 * A[v][t]['vw'] / max(A[v][t]['tv'], 1) - 100 * A[b][t]['vw'] / max(A[b][t]['tv'], 1) for t in com]
    dk = [A[v][t]['kept'] - A[b][t]['kept'] for t in com]
    print(f"  {v} - {b}: vw% lower in {sum(x < 0 for x in dv)}/{len(com)} (mean {np.mean(dv):+.2f}), kept higher in {sum(x > 0 for x in dk)}/{len(com)} (mean {np.mean(dk):+.2f})")
json.dump(A, open(f'{O}/sum14.json', 'w'))
