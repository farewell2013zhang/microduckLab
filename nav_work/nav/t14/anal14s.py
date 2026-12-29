"""t14/anal14s.py SUF: slide signature on trusted locks (out/TAG.feat_rp_SUF.jsonl + frames npz).
Net frames of trusted locks that were on target earlier: 'on' (on target, visible) vs 'slid' (target visible, lock off it).
Per cue AUC (slid high = cue says slide): -a (appearance LLR of the object mask), area ratio to median of the last 7 measured,
|log area ratio|, step ratio to median step, -iouh, -e, -w, first-frame-of-slide only. Short summary printed."""
import sys, json, math, numpy as np
O = '/Users/samsung-pc/MicroduckLab/nav_work/nav/t14'
RECS = [f'{a}_l_s{s}' for a in ('t9b', 't9f1', 't9f2', 't9f12') for s in (37, 39, 42)]
suf = sys.argv[1]


def auc(p, n):
    p = np.asarray([x for x in p if x is not None and np.isfinite(x)], float); n = np.asarray([x for x in n if x is not None and np.isfinite(x)], float)
    if len(p) == 0 or len(n) == 0: return float('nan'), len(p), len(n)
    return round(float(((p[:, None] > n[None]).sum() + 0.5 * (p[:, None] == n[None]).sum()) / (len(p) * len(n))), 3), len(p), len(n)


R = {'on': [], 'slid': [], 'onset': []}
for t in RECS:
    try:
        F = [json.loads(l) for l in open(f'{O}/out/{t}.feat_rp_{suf}.jsonl')]; Z = np.load(f'{O}/frames_{t}_rp_{suf}_v.npz')
    except FileNotFoundError:
        continue
    on, vis = Z['on'], Z['vis']
    by = {}
    for f in F: by.setdefault(f['L'], []).append(f)
    for L, fs in by.items():
        areas = []; steps = []; was_on = False; prev_lab = None; a_hist = []
        for f in fs:
            r = f['r']
            if r >= len(on): break
            ar = None; sr = None
            if f['area'] and f['area'] >= 3:
                if len(areas) >= 3: ar = f['area'] / max(1.0, float(np.median(areas[-7:])))
                areas.append(f['area'])
            if f['dx'] is not None:
                s = math.hypot(f['dx'], f['dy'])
                if len(steps) >= 3: sr = s / max(1.0, float(np.median(steps[-7:])))
                steps.append(s)
            ad = None
            if f['a'] is not None:
                if len(a_hist) >= 3: ad = f['a'] - float(np.median(a_hist[-7:]))
                a_hist.append(f['a'])
            if not f['tr']: continue
            lab = None
            if vis[r] and on[r]: lab = 'on'; was_on = True
            elif vis[r] and not on[r] and was_on: lab = 'slid'
            if lab is None: continue
            row = dict(na=None if f['a'] is None else -f['a'], nad=None if ad is None else -ad, ar=ar, lar=None if ar is None else abs(math.log(ar)), sr=sr,
                       niouh=None if f['iouh'] is None else -f['iouh'], ne=None if f['e'] is None else -f['e'], nw=None if f['w'] is None else -f['w'])
            R[lab].append(row)
            if lab == 'slid' and prev_lab == 'on': R['onset'].append(row)
            prev_lab = lab
print(f'{suf}: trusted net frames on {len(R["on"])} slid {len(R["slid"])} slide onsets {len(R["onset"])}')
for k in ('na', 'nad', 'ar', 'lar', 'sr', 'niouh', 'ne', 'nw'):
    a1 = auc([r[k] for r in R['slid']], [r[k] for r in R['on']]); a2 = auc([r[k] for r in R['onset']], [r[k] for r in R['on']])
    q = lambda L: np.percentile([r[k] for r in L if r[k] is not None], [10, 50, 90]).round(2).tolist() if any(r[k] is not None for r in L) else None
    print(f'  {k:5s} AUC slid {a1[0]} (n {a1[1]}/{a1[2]})  onset {a2[0]} (n {a2[1]})  p10/50/90 on {q(R["on"])} slid {q(R["slid"])}')
