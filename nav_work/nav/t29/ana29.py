"""t29/ana29.py SUF: step 1 analysis of the T29LOG replay (c3m3). Per lock (birth route net / chain / mem; wrong-born = not on target at
birth, W = tracked-off-target frames of the segment, ON = on-target frames): trust-window frames (e, q99, camera turn, ToF on the blob),
chain hits for chain births. Open-loop "would it still be born + trusted" under rules (noise unit a, ToF factors) -> blocked wrong W /
blocked right ON per route. Writes res/ana29_SUF.json (per lock) and prints tables."""
import sys, json, math, numpy as np, collections
N = '/Users/samsung-pc/MicroduckLab/nav_work/nav'; O = f'{N}/t29'; suf = sys.argv[1]
TAGS = [f'{a}_l_s{s}' for a in ('t9b', 't9f1', 't9f2', 't9f12') for s in (37, 39, 42)]
TE = 4.0


def lam(ev, tv):
    if tv is None or not ev or ev.get('nc', 0) == 0: return 0.0
    TF, TS, TM = tv
    if ev['nm'] > 0: return -TM
    if ev['nf'] >= max(1, 0.5 * ev['nc']) and ev['nh'] == 0: return TF
    if ev['ns'] > 0 and ev['ns'] >= ev['nh'] - ev['ns']: return TS
    return 0.0


def evh(tf):   # chain hit 'tf' list -> ev dict
    if not tf: return None
    return dict(nc=tf[0], nf=tf[1], nh=tf[2], ns=tf[3], nm=tf[4], dmin=tf[5])


def passes(e, q, ev, a, tv):
    if e is None: return None
    thr = max(TE, a * q) if a > 0 else TE
    return e >= thr * math.exp(lam(ev, tv))


L = []
for tag in TAGS:
    rows = [json.loads(l) for l in open(f'{O}/out/{tag}.trk_rp_{suf}.jsonl')]
    fz = np.load(f'{O}/sc/frames_{tag}_rp_{suf}_v19.npz'); trk, on = fz['trk'], fz['on']; n = len(trk)
    lg = [json.loads(l) for l in open(f'{O}/out/{tag}.t29_rp_{suf}.jsonl')]
    byi = collections.defaultdict(list); chains = {}
    for r in lg:
        if r.get('chain'): chains[r['i']] = r
        else: byi[r['i']].append(r)
    Z = np.load(f'{N}/t19/truth/{tag}.truth19.npz'); dist = Z['dist']
    prevp = ''; prevst = ''; i = 0
    while i < n:
        r = rows[i]
        if r['st'] == 'track' and not (isinstance(r['tr'], list) and r['tr'] and r['tr'][-1] == 'hold') and (prevst != 'track' or r['path'] != prevp):
            p = r['path']; pre = p.split('@')[0] if '@' in p else 'net'; kind = pre
            if pre == 'mem':
                t = r['tr']; kind = t[-1] if (isinstance(t, list) and t and t[-1] in ('mem', 'chain')) else 'mem?'
            j = i
            while j + 1 < n and rows[j + 1]['st'] == 'track' and rows[j + 1]['path'] == p: j += 1
            seg = np.arange(i, j + 1); W = int((trk[seg] & ~on[seg]).sum()); ONf = int((trk[seg] & on[seg]).sum())
            win = []
            for k in range(i, min(j + 2, i + 12)):
                for x in byi.get(k, []):
                    if x['path'] in (p, None) and (k == i or not x['newl']): win.append(x)
            win = win[:4]
            L.append(dict(tag=tag, i=i, len=int(j - i + 1), kind=kind, right=bool(on[i]), W=W, ON=ONf, dist=float(dist[i]),
                          win=[[x['i'], x['e'], x['q99'], x['rot'], x['tof'], x['tr'], x['ns']] for x in win],
                          ch=chains.get(i)))
            prevp, prevst = p, 'track'; i = j + 1; continue
        prevp = r['path']; prevst = r['st']; i += 1
json.dump(L, open(f'{O}/res/ana29_{suf}.json', 'w'))


def survive(o, a, tv, kmax=3):
    """open loop: the lock is still born (chain: >= 2 of its logged hits strong) and earns trust in its first kmax measured frames"""
    if o['kind'] == 'chain' and o['ch']:
        hs = [passes(h.get('e0'), h.get('q') or 0.0, evh(h.get('tf')), a, tv) for h in o['ch']['h']]
        if sum(1 for x in hs if x) < 2: return False
    ps = [passes(w[1], w[2], w[4], a, tv) for w in o['win'][:kmax]]
    return any(ps) if any(x is not None for x in ps) else True   # never measured: c3 drops it anyway; count as unchanged


def table(a, tv, name):
    S = collections.defaultdict(lambda: [0, 0, 0, 0, 0, 0, 0, 0])
    for o in L:
        k = o['kind'] if o['kind'] in ('net', 'chain', 'mem') else 'other'
        s = survive(o, a, tv); d = S[k]
        if not o['right']: d[0] += 1; d[1] += o['W']; d[2] += int(not s); d[3] += o['W'] * int(not s)
        else: d[4] += 1; d[5] += o['ON']; d[6] += int(not s); d[7] += o['ON'] * int(not s)
    tot = [sum(S[k][x] for k in S) for x in range(8)]
    print(f"{name:28s} " + '  '.join(f"{k}: wrongW {d[3]}/{d[1]} ({d[2]}/{d[0]}) rightON {d[7]}/{d[5]} ({d[6]}/{d[4]})" for k, d in sorted(S.items()))
          + f"  | ALL wrongW {tot[3]}/{tot[1]} ({100 * tot[3] / max(tot[1], 1):.0f}%) rightON {tot[7]}/{tot[5]} ({100 * tot[7] / max(tot[5], 1):.0f}%)")


if __name__ == '__main__':
    print('locks', len(L), collections.Counter((o['kind'], o['right']) for o in L))
    # descriptive at the trust-earning frame (first window frame with tr=1), wrong vs right
    for k in ('net', 'chain', 'mem'):
        for right in (False, True):
            X = [o for o in L if o['kind'] == k and o['right'] == right]
            tf = [next((w for w in o['win'] if w[5]), None) for o in X]; tf = [(w, o) for w, o in zip(tf, X) if w is not None and w[1] is not None]
            if not tf: continue
            wt = np.array([o['W'] if not right else o['ON'] for w, o in tf], float) + 1e-9
            rot = np.array([w[3] if w[3] is not None else np.nan for w, o in tf]); eq = np.array([w[1] / max(w[2], 1e-3) for w, o in tf])
            cov = np.array([w[4].get('nc', 0) > 0 for w, o in tf]); flat = np.array([lam(w[4], (1, 1, 1)) == 1 and w[4]['nf'] > 0 for w, o in tf])
            still = np.array([w[4].get('ns', 0) > 0 and w[4].get('nm', 0) == 0 for w, o in tf]); moved = np.array([w[4].get('nm', 0) > 0 for w, o in tf])
            dm = np.array([w[4].get('dmin') if w[4].get('dmin') is not None else np.nan for w, o in tf])
            fw = lambda m: 100 * wt[m].sum() / wt.sum()
            print(f"{k:5s} {'right' if right else 'wrong'} n {len(tf):4d} frames {int(wt.sum()):6d} | rot med {np.nanmedian(rot):5.2f} share>3deg {fw(rot > 3):4.0f}% | e/q99 med {np.median(eq):4.2f} share<1 {fw(eq < 1):4.0f}% "
                  f"| ToF cov {fw(cov):4.0f}% flat {fw(flat):4.0f}% still {fw(still):4.0f}% moved {fw(moved):4.0f}% | hit dmin med {np.nanmedian(dm) if np.isfinite(dm).any() else -1:4.2f}  (frame-weighted %)")
    LN2, LN4 = math.log(2), math.log(4)
    table(0, None, 'c3m3 (no rule)')
    for a in (0.5, 0.75, 1.0, 1.5):
        table(a, None, f'noise a={a}')
    for tv in ((LN4, LN2, LN2), (LN4, 0, 0), (0, LN2, 0), (LN4, LN2, 0), (math.log(8), LN2, LN2)):
        table(0, tv, 'ToF ' + ':'.join(f'{x:.2f}' for x in tv))
    for a in (0.5, 0.75, 1.0):
        for tv in ((LN4, LN2, LN2), (LN4, 0, LN2)):
            table(a, tv, f'both a={a} ' + ':'.join(f'{x:.2f}' for x in tv))
