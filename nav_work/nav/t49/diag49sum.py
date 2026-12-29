"""t49/diag49sum.py: numbers for the user's questions from out/diag/*.pkl (tune only)."""
import sys, glob, pickle, collections
sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/t49')
import numpy as np, ref46 as M, ref49 as R9
P = [pickle.load(open(f, 'rb')) for f in sorted(glob.glob('/Users/samsung-pc/MicroduckLab/nav_work/nav/t49/out/diag/*.pkl'))]
L = []


def bestb(r):
    bs = [b for b in r['bodies'] if isinstance(b.get('body'), np.ndarray)]
    if not bs: return None
    return max(bs, key=lambda b: (b['strict'], -len(b['why']), b['iou']))


def runs(x):
    best = cur = 0
    for v in x:
        cur = cur + 1 if v else 0; best = max(best, cur)
    return best


def arr(b):
    S = [s for s in (b['ser'] or []) if 'r' in s]
    if len(S) < 6: return None
    return (np.array([s['tau'] for s in S]), np.array([s['r'] for s in S]), np.array([s['ds'] for s in S]), np.array([s['se'] for s in S]), S)


def t48fit(TT, R, DS):
    A = np.zeros((3 * len(TT), 7)); y = R.reshape(-1)
    for c in range(3):
        A[c::3, c] = np.minimum(TT, 0); A[c::3, 3 + c] = np.maximum(TT, 0); A[c::3, 6] = DS[:, c]
    p = np.linalg.lstsq(A, y, rcond=None)[0]; res = (y - A @ p).reshape(-1, 3)
    return 1 - (res ** 2).sum() / max((y ** 2).sum(), 1e-9), res


for kind in ('MISS', 'FOUND'):
    S = [p for p in P if p['seg']['detected'] == (kind == 'FOUND')]
    L.append(f'\n## {kind} tune segments (n={len(S)}): per-frame sub-tests of the best target body (T48 frozen)')
    L.append('| seg | n | dist | body frames | strict frames | max consec strict | per-frame pattern (S strict, letters = failed tests: w=some window, a=all-windows, t=trajectory, v=edge vote, . = no body) |')
    L.append('|---|---|---|---|---|---|---|')
    cnt = collections.Counter(); nb = 0; only1 = collections.Counter()
    for p in S:
        pat = []; st = []
        for r in p['rows']:
            b = bestb(r)
            if b is None: pat.append('.'); st.append(False); continue
            nb += 1; why = b['why']; fl = set()
            for w in why:
                if w.startswith('win'): fl.add('a')
                if w == 'nowin' or w == 'beforeafter': fl.add('w')
                if w.startswith('traj'): fl.add('t')
                if w.startswith('vote'): fl.add('v')
            for f_ in fl: cnt[f_] += 1
            if len(fl) == 1: only1[next(iter(fl))] += 1
            pat.append('S' if b['strict'] else ''.join(sorted(fl)) or '?'); st.append(b['strict'])
        s = p['seg']
        L.append(f"| {s['tag'][-4:]} {s['f0']}-{s['f1']} | {len(p['rows'])} | {np.median([r['dist'] for r in p['rows']]):.2f} | {sum(x != '.' for x in pat)} | {sum(st)} | {runs(st)} | {' '.join(pat)} |")
    L.append(f'frames with a target body {nb}; failed-test counts {dict(cnt)}; frames failing exactly one test {dict(only1)}')

# ---------- Q1: trajectory verdicts vs measurement
L.append('\n## trajectory test: T48 verdict vs measurement quality (bodies on the target, tune)')
rows = []
for p in P:
    for r in p['rows']:
        for b in r['bodies']:
            if not isinstance(b.get('body'), np.ndarray): continue
            a = arr(b)
            if a is None: continue
            TT, R, DS, SE, S = a
            r2, res = t48fit(TT, R, DS)
            e = (res ** 2).sum(1); tot = e.sum() + 1e-9
            q = dict(found=p['seg']['detected'], strict=b['strict'], t48=bool(b['traj'] and b['traj']['r2'] >= 0.5 and not any(w.startswith('traj') for w in b['why'])),
                     r2=r2, amp=float(np.abs(R[:, :2]).max()), se=float(np.median(SE[:, :2])),
                     sh_inv=float(e[np.array([s['fvb'] < 0.5 for s in S])].sum() / tot), sh_long=float(e[np.abs(TT) >= 0.9].sum() / tot),
                     sh_rot=float(e[np.array([s['roterr'] > 0.5 for s in S])].sum() / tot), sh_om=float(e[np.array([s['om'] > 0.5 for s in S])].sum() / tot),
                     sh_big=float(e[np.array([s['fm'] > 8 for s in S])].sum() / tot),
                     n_inv=float(np.mean([s['fvb'] < 0.5 for s in S])), n_rot=float(np.mean([s['roterr'] > 0.5 for s in S])),
                     n_long=float(np.mean(np.abs(TT) >= 0.9)), n_big=float(np.mean([s['fm'] > 8 for s in S])), nl=len(TT), dist=r['dist'])
            sf = R9.smooth_fit(TT, R, DS, SE)
            q['chi2r'] = sf['chi2r'] if sf else np.nan; q['sz'] = sf['z'] if sf else 0; q['sg'] = sf['g'] if sf else 0
            q['t49'] = bool(sf and sf['ok']); q['why49'] = sf['why'] if sf else 'none'
            # residual relative to own noise, per lag: where are the |res|/se > 3 lags?
            rows.append(q)
bad = [q for q in rows if not q['t48']]; good = [q for q in rows if q['t48']]
L.append(f'bodies with a series: {len(rows)}; T48 trajectory pass {len(good)}, fail {len(bad)}')
for nm, G in (('fail', bad), ('pass', good)):
    if not G: continue
    m = lambda k: np.median([q[k] for q in G])
    L.append(f'T48 {nm}: median r2 {m("r2"):.2f}, max |r| {m("amp"):.2f} px, se {m("se"):.2f} px, lags {m("nl"):.0f}; residual energy share from: lags with < 50 % valid body px {m("sh_inv"):.2f} (share of lags {m("n_inv"):.2f}), |tau| >= 0.9 s {m("sh_long"):.2f} ({m("n_long"):.2f}), sensor-vs-truth rotation error > 0.5 deg {m("sh_rot"):.2f} ({m("n_rot"):.2f}), fitted rotation residual > 0.5 deg {m("sh_om"):.2f}, body flow > 8 px {m("sh_big"):.2f} ({m("n_big"):.2f})')
    L.append(f'   noise-aware smooth fit (TRAJ3): chi2r median {np.nanmedian([q["chi2r"] for q in G]):.2f} p90 {np.nanpercentile([q["chi2r"] for q in G], 90):.2f}; '
             f'pass {sum(q["t49"] for q in G)}/{len(G)}; fail reasons {dict(collections.Counter(q["why49"] for q in G if not q["t49"]))}')
fs = [q for q in rows if q['found'] and q['strict']]
if fs: L.append(f'calibration: strict bodies of T47-found segments n={len(fs)}: chi2r median {np.median([q["chi2r"] for q in fs]):.2f} p90 {np.percentile([q["chi2r"] for q in fs], 90):.2f}, smooth z median {np.median([q["sz"] for q in fs]):.1f}')
amp_ratio = [q['amp'] / max(q['se'], 1e-3) for q in bad]
L.append(f'T48 fails: signal/noise (max |r| / se) median {np.median(amp_ratio):.1f}; fails with r2 < 0.5 although the smooth fit is within noise (chi2r <= 4): '
         f'{sum(1 for q in bad if q["r2"] < 0.5 and q["chi2r"] <= 4)}/{sum(1 for q in bad if q["r2"] < 0.5)}')
print('\n'.join(L))
