"""t19/sum19.py: phase 1A summary -> stdout (redirect to res/phase1a.txt). c3 replay of the 12 tuning recordings with the camera step
logged (= t17/c3f, the T17/T18 c3 baseline), real (REALSTEP=real) and truth (REALSTEP=truth); metrics of t18/m17.py
(vw / kept / AW-per-tracked); blob lines from res/blobs19.txt (blobs19.py) if present; step sanity from logs/rs_TAG.txt."""
import sys, os, re, collections
N = '/Users/samsung-pc/MicroduckLab/nav_work/nav'; sys.path.insert(0, f'{N}/t18')
import m17
ARMS = [('logged', 't17', 'c3f'), ('real', 't19', 'real'), ('truth', 't19', 'truth')]
A = {}
for nm, d, v in ARMS:
    R = {}
    for t in m17.RECS:
        try: R[t] = m17.stats(f'{N}/{d}/frames_{t}_rp_{v}_v.npz', f'{N}/{d}/out/{t}.score_rp_{v}_v_h.json')
        except FileNotFoundError: pass
    A[nm] = R
print('T19 phase 1A: c3 (h2 + TRUST=ev:4:1:3:30 ACQ=gap:2:22:4:2 SHOLD=mem:150:0:1:0.5) on the 12 tuning recordings, score TRUTH=v')
print('step: logged = twin robot-side step (t17/c3f run, cache t13a/cache); real = truth FK at t-d + robot-like sensor errors; truth = truth FK at render time')
print('vw% = wrong tracked frames while target visible / tracked-visible; kept = kept-visible %; AW/trk = all wrong-lock frames / tracked; trk% = tracked / all\n')
print('## pooled')
for nm, _, _ in ARMS: print(m17.line(nm, A[nm]))
for nm in ('real', 'truth'): print(m17.cmp(A['logged'], A[nm], 'logged', nm))
print(m17.cmp(A['real'], A['truth'], 'real', 'truth'))
print('\n## per recording  vw% / kept / AW-per-trk% / trk%')
print(f"{'rec':13s}" + ''.join(f'{nm:>28s}' for nm, _, _ in ARMS))
for t in m17.RECS:
    row = f'{t:13s}'
    for nm, _, _ in ARMS:
        r = A[nm].get(t)
        row += ' ' * 28 if r is None else f"{100 * r['vw'] / max(r['tv'], 1):7.1f}{r['kept']:7.1f}{100 * r['aw'] / max(r['trk'], 1):7.1f}{100 * r['trk'] / max(r['n'], 1):7.1f}"
    print(row)
B = f'{N}/t19/res/blobs19.txt'
if os.path.exists(B):
    print('\n## net blobs at TE=4 (blobs19.py: own cache mask, every 10th net frame; simplified partB labels)')
    P = collections.defaultdict(lambda: [0, 0, 0, 0])
    for l in open(B):
        a = l.split()
        if len(a) < 10: continue
        k = a[1]
        m, ms = map(int, re.findall(r'mover_blobs (\d+) strong (\d+)', l)[0]); s, ss = map(int, re.findall(r'static_blobs (\d+) strong (\d+)', l)[0])
        for g in (k + ' all', k + ' ' + a[0].split('_')[0]):
            P[g][0] += m; P[g][1] += ms; P[g][2] += s; P[g][3] += ss
    for k in sorted(P):
        m, ms, s, ss = P[k]
        print(f'{k:22s} mover blobs {m:6d} recall {100 * ms / max(m, 1):5.1f}%   static blobs {s:7d} strong {100 * ss / max(s, 1):5.1f}%')
print('\n## camera step error vs truth (fast pairs, rot >= 1 deg; realstep19.py sample every 6th frame): real p50/p90, logged (rb) p50/p90 deg')
for t in m17.RECS:
    f = f'{N}/t19/logs/rs_{t}.txt'
    if not os.path.exists(f): continue
    L = open(f).read()
    g = lambda k: re.search(rf'{k}\s*: step err vs truth deg fast med ([\d.]+) p90 ([\d.]+)', L)
    r, b = g('real'), g('rb')
    if r and b: print(f'{t:13s} real {r.group(1)} / {r.group(2)}   logged {b.group(1)} / {b.group(2)}')
