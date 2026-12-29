"""t27/mem27.py SUF [--truth]: T27 step 1 - what separates wrong SHOLD memory relocks (mem@) from right ones (12 tuning recs, c3r replay
with MEMLOG; rows out/TAG.trk_rp_SUF.jsonl, offers out/TAG.mem_rp_SUF.jsonl, blob masks out/TAG.memb_rp_SUF.npz; score frames sc/).
Relock segment = from the accepted offer frame while the output is 'track' on the same lock path (incl. hold frames on it).
right = the lock point is on the target at the relock frame (score 'on', as err25 'born on target'); W = tracked & not on frames.
--truth: also the truth target mask vs blob / memory at the relock frame (reads the images; slower).
Writes res/mem27_SUF.json (per relock) and prints tables + AUCs (higher = more likely right)."""
import sys, os, json, numpy as np
N = '/Users/samsung-pc/MicroduckLab/nav_work/nav'; sys.path.insert(0, f'{N}/t7'); sys.path.insert(0, f'{N}/t19/truth'); sys.path.insert(0, f'{N}/t7q')
TAGS = [f'{a}_l_s{s}' for a in ('t9b', 't9f1', 't9f2', 't9f12') for s in (37, 39, 42)]
T27 = f'{N}/t27'
suf = sys.argv[1]; TRUTH = '--truth' in sys.argv


def auc(x, y):
    """P(x_right > x_wrong) with ties 0.5; x values, y 1 = right"""
    x = np.asarray(x, float); y = np.asarray(y, bool); ok = np.isfinite(x); x, y = x[ok], y[ok]
    a, b = x[y], x[~y]
    if len(a) == 0 or len(b) == 0: return float('nan'), len(a), len(b)
    r = np.argsort(np.argsort(np.r_[a, b], kind='mergesort'), kind='mergesort').astype(float)
    # average ranks for ties
    v = np.r_[a, b]; o = np.argsort(v, kind='mergesort'); rk = np.empty(len(v)); i = 0
    while i < len(v):
        j = i
        while j + 1 < len(v) and v[o[j + 1]] == v[o[i]]: j += 1
        rk[o[i:j + 1]] = 0.5 * (i + j) + 1; i = j + 1
    U = rk[:len(a)].sum() - len(a) * (len(a) + 1) / 2
    return float(U / (len(a) * len(b))), len(a), len(b)


def load_all():
    E = []
    if TRUTH:
        import cv2
        from load import load
        from truth19 import truth_v19
    for tag in TAGS:
        rows = [json.loads(l) for l in open(f'{T27}/out/{tag}.trk_rp_{suf}.jsonl')]
        fz = np.load(f'{T27}/sc/frames_{tag}_rp_{suf}_v19.npz'); trk, vis, on = fz['trk'], fz['vis'], fz['on']; n = len(trk)
        Z = np.load(f'{N}/t19/truth/{tag}.truth19.npz'); Z = {k: Z[k] for k in Z.files}
        offs = [json.loads(l) for l in open(f'{T27}/out/{tag}.mem_rp_{suf}.jsonl')]
        B = np.load(f'{T27}/out/{tag}.memb_rp_{suf}.npz') if os.path.exists(f'{T27}/out/{tag}.memb_rp_{suf}.npz') else None
        F = load(tag, f'{N}/t9/runs')['F'] if TRUTH else None
        for o in offs:
            i = o['i']
            if i >= n: continue
            o['tag'] = tag
            if not o['acc']:
                o['seg'] = 0; E.append(o); continue
            p = rows[i]['path']; j = i
            while j + 1 < n and rows[j + 1]['st'] == 'track' and rows[j + 1]['path'] == p: j += 1
            seg = np.arange(i, j + 1)
            o['seg'] = len(seg); o['W'] = int((trk[seg] & ~on[seg]).sum()); o['ON'] = int((trk[seg] & on[seg]).sum())
            o['right'] = int(bool(on[i])); o['vis'] = int(bool(vis[i])); o['tdist'] = float(Z['dist'][i]) if np.isfinite(Z['dist'][i]) else None
            o['speed'] = float(Z['speed'][i]); o['still_s'] = float(Z['still_s'][i])
            cu, cv = Z['cu_v'][i], Z['cv_v'][i]
            o['dtgt'] = float(np.hypot(o['cu'] - cu, o['cv'] - cv)) if (vis[i] and np.isfinite(cu)) else None
            o['src_on'] = int(bool(on[o['src']])) if (o.get('src') is not None and o['src'] < n) else None
            # post-lock evidence: strong frames in the first 3 net frames of the segment (row tr = [n_net, ns, trusted, ...])
            ns3 = None; tr3 = None
            for k in seg:
                t = rows[k]['tr']
                if isinstance(t, list) and len(t) >= 3 and isinstance(t[0], int) and t[0] >= 3: ns3 = t[1]; tr3 = t[2]; break
            o['ns3'] = ns3; o['tr3'] = tr3
            # how the segment ended
            o['end'] = rows[j + 1]['dr'] if j + 1 < n else None
            if TRUTH and B is not None and f'b{i}' in B.files:
                bgr = cv2.imread(F['path'][i]); tm = truth_v19(bgr, Z, i)[0]
                t4 = tm[::4, ::4]; sh = t4.shape
                b4 = np.unpackbits(B[f'b{i}'])[:sh[0] * sh[1]].reshape(sh).astype(bool)
                m4 = np.unpackbits(B[f'm{i}'])[:sh[0] * sh[1]].reshape(sh).astype(bool)
                o['t_in_b'] = float((t4 & b4).sum() / max(b4.sum(), 1)); o['t_in_m'] = float((t4 & m4).sum() / max(m4.sum(), 1))
                o['tpx'] = int(t4.sum())
            E.append(o)
    return E


def main():
    E = load_all()
    A = [e for e in E if e['acc']]
    json.dump(E, open(f'{T27}/res/mem27_{suf}.json', 'w'))
    R = [e for e in A if e['right']]; Wr = [e for e in A if not e['right']]
    P = print
    P(f"offers {len(E)}, accepted (mem@ relocks) {len(A)}: right {len(R)} wrong {len(Wr)}")
    P(f"frames in relock segments: wrong-lock W {sum(e['W'] for e in A)} (wrong-born {sum(e['W'] for e in Wr)}, right-born later slid {sum(e['W'] for e in R)}), on-target {sum(e['ON'] for e in A)} (right-born {sum(e['ON'] for e in R)})")
    nw = sum(e['W'] for e in Wr)
    for key, fn in (('table existed', lambda e: e['tab']), ('LLR known', lambda e: e['s'] is not None), ('during hold', lambda e: e['hold']),
                    ('trusted at once', lambda e: e['tr']), ('memory source on target', lambda e: e['src_on']), ('target visible', lambda e: e['vis']),
                    ('touches border', lambda e: e['brd'])):
        P(f"\n== {key}")
        for val in sorted({fn(e) for e in A}, key=str):
            a = [e for e in A if fn(e) == val]; r = [e for e in a if e['right']]; w = [e for e in a if not e['right']]
            P(f"  {str(val):5s} relocks {len(a):4d}  right {len(r):4d} (on fr {sum(e['ON'] for e in r):6d})  wrong {len(w):4d} (W fr {sum(e['W'] for e in w):6d}, {100*sum(e['W'] for e in w)/max(nw,1):4.1f}% of wrong-born W)")
    feats = {
        'ov': lambda e: e['ov'], 'ovm (blob in undilated mem)': lambda e: e['ovm'], 'covm (mem covered by blob)': lambda e: e['covm'],
        'LLR s': lambda e: e['s'], 'log2 area/marea': lambda e: np.log2(max(e['area'], 1) / max(e['marea'], 1)),
        'image share': lambda e: e['area'] / (360 * 640), 'age': lambda e: e['age'], 'epi e': lambda e: e['e'], 'epi share w': lambda e: e['w'],
        'e - g75': lambda e: None if e['e'] is None else e['e'] - (e['g75'] or 0), 'smem (mem place now)': lambda e: e['smem'],
        'sring (ring of blob)': lambda e: e['sring'], 's - sring': lambda e: None if (e['s'] is None or e['sring'] is None) else e['s'] - e['sring'],
        'smem - smring': lambda e: None if (e['smem'] is None or e['smring'] is None) else e['smem'] - e['smring'],
        'floor dist blob': lambda e: e['fd'], 'floor dist mem': lambda e: e['fdm'], 'n passing blobs': lambda e: e['np'], 'n blobs': lambda e: e['nbl'],
        'centroid shift / sqrt(marea)': lambda e: None if e['mcu'] is None else np.hypot(e['cu'] - e['mcu'], e['cv'] - e['mcv']) / np.sqrt(max(e['marea'], 1)),
        'ns in first 3 net fr': lambda e: e['ns3'], 'hold': lambda e: e['hold'], 'tab': lambda e: e['tab'],
    }
    if TRUTH: feats.update({'t_in_b (truth)': lambda e: e.get('t_in_b'), 't_in_m (truth)': lambda e: e.get('t_in_m')})
    P("\n== cue  AUC (right > wrong)  n_right n_wrong | median right / wrong | frame-weighted AUC (right by ON, wrong by W)")
    y = np.array([e['right'] for e in A])
    for k, fn in feats.items():
        x = np.array([np.nan if fn(e) is None else float(fn(e)) for e in A])
        a, nr, nwr = auc(x, y)
        ok = np.isfinite(x)
        mr = np.median(x[ok & (y == 1)]) if (ok & (y == 1)).any() else np.nan; mw = np.median(x[ok & (y == 0)]) if (ok & (y == 0)).any() else np.nan
        # frame-weighted: replicate by weights (cap for speed)
        wts = np.array([max(1, e['ON']) if e['right'] else max(1, e['W']) for e in A])
        xx = np.repeat(x[ok], np.minimum(wts[ok], 400)); yy = np.repeat(y[ok], np.minimum(wts[ok], 400))
        aw = auc(xx, yy)[0]
        P(f"  {k:32s} {a:5.3f}  {nr:4d} {nwr:4d} | {mr:8.3f} / {mw:8.3f} | {aw:5.3f}")
    # quartile tables for the main candidate cues
    def qt(name, fn, edges):
        P(f"\n== {name}: bin  relocks right/wrong  ON(right) / W(wrong)")
        for lo, hi in zip(edges[:-1], edges[1:]):
            a = [e for e in A if fn(e) is not None and lo <= fn(e) < hi]
            r = [e for e in a if e['right']]; w = [e for e in a if not e['right']]
            P(f"  [{lo:g},{hi:g})  {len(r):4d}/{len(w):4d}   {sum(e['ON'] for e in r):6d} / {sum(e['W'] for e in w):6d}")
        a = [e for e in A if fn(e) is None]
        if a: P(f"  None  {sum(1 for e in a if e['right']):4d}/{sum(1 for e in a if not e['right']):4d}   {sum(e['ON'] for e in a if e['right']):6d} / {sum(e['W'] for e in a if not e['right']):6d}")
    qt('LLR s', lambda e: e['s'], [-99, 0.5, 1.0, 1.5, 2.0, 2.5, 99])
    qt('log2 area/marea', lambda e: np.log2(max(e['area'], 1) / max(e['marea'], 1)), [-99, -3, -1, 0, 1, 2, 99])
    qt('epi e', lambda e: e['e'], [0, 0.5, 2, 4, 8, 1e9])
    qt('epi share w', lambda e: e['w'], [0, 0.05, 0.2, 0.4, 1.01])
    qt('s - sring', lambda e: None if (e['s'] is None or e['sring'] is None) else e['s'] - e['sring'], [-99, -0.5, 0, 0.5, 1, 99])
    qt('age', lambda e: e['age'], [0, 5, 15, 45, 90, 151])
    qt('floor dist blob (m)', lambda e: e['fd'], [0, 0.5, 1, 2, 4, 99])
    qt('image share', lambda e: e['area'] / (360 * 640), [0, 0.005, 0.02, 0.05, 0.15, 1.01])
    qt('ns in first 3 net fr', lambda e: e['ns3'], [0, 1, 2, 9])
    if TRUTH:
        qt('truth target share of blob', lambda e: e.get('t_in_b'), [0, 0.01, 0.2, 0.5, 1.01])
        qt('truth target share of memory', lambda e: e.get('t_in_m'), [0, 0.01, 0.2, 0.5, 1.01])
    P("\n== longest wrong relocks")
    for e in sorted(Wr, key=lambda e: -e['W'])[:12]:
        P(f"  {e['tag']} f{e['i']} W{e['W']} seg{e['seg']} s={e['s']} tab{e['tab']} tr{e['tr']} area{e['area']} marea{e['marea']} age{e['age']} e={e['e']} w={e['w']} fd={e['fd']} hold{e['hold']} src_on{e['src_on']} vis{e['vis']} ns3={e['ns3']} sring={e['sring']} smem={e['smem']}")


main()
