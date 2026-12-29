"""t13a/bootk13.py SEEDS BASE ARM [EXCL]: pooled kept-visible (on-target frames / visible frames, t13a/frames_TAG_live_v.npz)
and pooled visible-wrong (why_13l_live.json) per arm, paired difference ARM - BASE with a seed-level bootstrap (10000 draws,
pooled frames per draw); EXCL = comma list of seeds left out (stall outliers) for a second pass. Per-seed values printed."""
import sys, json, numpy as np
O = '/Users/samsung-pc/MicroduckLab/nav_work/nav/t13d'
W = json.load(open(f'{O}/why_13l_live.json'))
S0 = [int(x) for x in sys.argv[1].split(',')]; A0, A1 = sys.argv[2], sys.argv[3]
EX = [int(x) for x in sys.argv[4].split(',')] if len(sys.argv) > 4 and sys.argv[4] else []


def get(a, s):
    Z = np.load(f'{O}/frames_{a}_l_s{s}_live_v.npz'); b = W[f'{a}_l_s{s}']['base']
    return dict(on=int((Z['trk'] & Z['vis'] & Z['on']).sum()), vis=int(Z['vis'].sum()), vw=b['vw'], tv=b['tv'])


def run(S, title):
    D = {a: [get(a, s) for s in S] for a in (A0, A1)}
    print(f'== {title}: seeds {S}')
    for a in (A0, A1):
        print(f'  {a}: kept per seed ' + ' '.join(f"{100*d['on']/max(d['vis'],1):.1f}" for d in D[a]) + '  vis-wrong per seed ' + ' '.join(f"{100*d['vw']/max(d['tv'],1):.1f}" for d in D[a]))
    rng = np.random.default_rng(0); n = len(S)
    pool = lambda a, ix, num, den: sum(D[a][i][num] for i in ix) / max(1, sum(D[a][i][den] for i in ix))
    for name, num, den in (('kept', 'on', 'vis'), ('vis-wrong', 'vw', 'tv')):
        full = [100 * pool(a, range(n), num, den) for a in (A0, A1)]
        dif = []
        for _ in range(10000):
            ix = rng.integers(0, n, n); dif.append(100 * (pool(A1, ix, num, den) - pool(A0, ix, num, den)))
        dif = np.array(dif); better = sum(1 for i in range(n) if (D[A1][i][num] / max(D[A1][i][den], 1) - D[A0][i][num] / max(D[A0][i][den], 1)) * (1 if name == 'kept' else -1) > 0)
        print(f'  {name}: {A0} {full[0]:.1f}  {A1} {full[1]:.1f}  diff {full[1]-full[0]:+.1f}  95% CI {np.percentile(dif,2.5):+.1f}..{np.percentile(dif,97.5):+.1f}  P(diff<0) {np.mean(dif<0):.2f}  seeds better {better}/{n}')


run(S0, 'all')
if EX: run([s for s in S0 if s not in EX], f'without {EX}')
