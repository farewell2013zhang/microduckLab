"""t42/ana42p2.py: calibration v2 of the colour-edge motion test from probe replays (tile records). Labels per still tracked frame:
M = lock on target and target moving (truth38 speed > 0.1 m/s), S = on target but target stopped, W = tracked, not on target.
Recomputes the moving share for tile thresholds tm = max(A, K x background noise); verdict rates; per-lock window simulation."""
import json, glob, os, numpy as np
from collections import defaultdict
N = '/Users/samsung-pc/MicroduckLab/nav_work/nav'
R = []
for p in sorted(glob.glob(f'{N}/t42/chk/probe_*.jsonl')):
    tag = os.path.basename(p)[6:-6]
    z = np.load(f'{N}/t28/sc/frames_{tag}_rp_c3c_v38.npz'); on = z['on']; trk = z['trk']
    sp = np.load(f'{N}/t38/truth/{tag}.truth38.npz')['speed']
    for L in open(p):
        r = json.loads(L); fx = r.get('fx42')
        if not fx or r['st'] != 'track': continue
        i = r['i']
        if i >= len(on) or not trk[i]: continue
        lab = ('M' if sp[i] > 0.1 else 'S') if on[i] else 'W'
        R.append(dict(tag=tag, id=r['id'], i=i, lab=lab, w=fx['w'], e=fx['ev']))
cnt = defaultdict(int)
for r in R: cnt[r['lab'] + ('' if r['e'] else '-none')] += 1
print('still tracked frames', len(R), dict(cnt))
def feats(e, A, K, CM):
    if e is None: return None
    tm = max(A, K * e['sig']); T = np.zeros(3); wt = wm = 0.0
    for n, w, med, a, b, c in e['tiles']:
        wt += w; wm += w if med > tm else 0.0; T += [a, b, c]
    if wt <= 0: return None
    M2 = np.array([[T[0], T[1]], [T[1], T[2]]]); cond = np.linalg.eigvalsh(M2)[0] / max(np.trace(M2), 1e-6)
    return wm / wt, cond, abs(e['ex'])
def verdict(f, MF, CM, EX):
    if f is None: return None
    mf, cond, ex = f
    if mf >= MF or ex >= EX: return 'move'
    if mf < 0.5 * MF and cond >= CM: return 'still'
    return None
print('pct of sig (bg noise px):', np.percentile([r['e']['sig'] for r in R if r['e']], [10, 50, 90]).round(3))
for lab in 'MSW':
    x = [r['e']['ex'] for r in R if r['e'] and r['lab'] == lab]
    print(f'  |ex| pct {lab}', np.percentile(np.abs(x), [25, 50, 75, 90]).round(4) if x else '-')
for A, K in ((0.25, 2.0), (0.35, 2.5), (0.5, 3.0), (0.75, 3.0)):
    F = [(r, feats(r['e'], A, K, 0)) for r in R]
    mfs = {lab: np.array([f[0] for r, f in F if f and r['lab'] == lab]) for lab in 'MSW'}
    print(f'tm=max({A},{K}sig): mean mf M {mfs["M"].mean():.3f} S {mfs["S"].mean():.3f} W {mfs["W"].mean():.3f}; pct50/75/90 M {np.percentile(mfs["M"], [50, 75, 90]).round(2)} W {np.percentile(mfs["W"], [50, 75, 90]).round(2)}')
    for MF in (0.1, 0.2, 0.3):
        for CM in (0.05, 0.15):
            for EX in (0.02, 1.0):
                out = []
                for lab in 'MSW':
                    v = [verdict(f, MF, CM, EX) for r, f in F if r['lab'] == lab]
                    n = max(len(v), 1); out.append(f'{lab} {v.count("move") / n:.2f}/{v.count("still") / n:.2f}/{v.count(None) / n:.2f}')
                print(f'   MF {MF} CM {CM} EX {EX}: ' + '  '.join(out))
    # window: first 4 still frames of each lock, majority rule
    G = defaultdict(list)
    for r, f in F: G[(r['tag'], r['id'])].append((r, f))
    for MF, CM, EX in ((0.2, 0.05, 0.02), (0.2, 0.15, 0.02), (0.3, 0.05, 1.0)):
        res = defaultdict(lambda: [0, 0, 0])
        for k, fs in G.items():
            fs = fs[:4]
            if len(fs) < 2: continue
            labs = [r['lab'] for r, _ in fs]; lab = max(set(labs), key=labs.count)
            v = [verdict(f, MF, CM, EX) for _, f in fs]; nm, ns, n = v.count('move'), v.count('still'), len(v)
            res[lab][0 if (nm * 2 >= n and nm > 0) else (1 if ns * 2 > n else 2)] += 1
        print(f'   window4 MF {MF} CM {CM} EX {EX}: locks ok/rej/unk ' + '  '.join(f'{l} {res[l]}' for l in 'MSW'))
