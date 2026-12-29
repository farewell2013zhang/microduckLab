"""t34/finl34.py (T34 rule) = t29/finl27.py SEEDS ARM [ARM...] = t21/fin21.py on t29 (base t34b) + kept3 (v19: kept excluding frames where the target has
been still, speed <= 0.1 m/s, for >= 3 s, still time from the truth sim_t; as t23/fin23.py) + the T26c decision rule. Orig: t21/fin21.py SEEDS ARM [ARM...]: T21 online paired summary, each ARM vs base t21b (copy of t18/fin18.py). Seed bootstrap 95% CI
(4000 resamples of per-seed differences) and P(diff<0). Nav from table_17.py rows; tracking from m17.stats on TRUTH=v and v19 frames.
search % = 100 - follow 'locked' %."""
import sys, subprocess, re, os, numpy as np
N = '/Users/samsung-pc/MicroduckLab/nav_work/nav'; sys.path.insert(0, f'{N}/t34')
import m17
S = [int(x) for x in sys.argv[1].split(',')]; ARMS = sys.argv[2:]; B = os.environ.get('FINB', 't34b')
out = subprocess.run([sys.executable, f'{N}/t34/table_17.py', ','.join([B] + ARMS), sys.argv[1]], capture_output=True, text=True).stdout
open(f'{N}/t34/res/tableb_{len(S)}_{"_".join(ARMS)}.txt', 'w').write(out)
hdr = None; R = {}
for L in out.splitlines():
    c = [x.strip() for x in L.strip().strip('|').split('|')]
    if c and c[0] == 'run' and hdr is None: hdr = c
    elif hdr and c and re.match(r't[0-9]+[a-z]+_l_s\d+$', c[0]):
        R[c[0]] = {h: (float(v) if re.match(r'^-?[\d.]+$', v) else np.nan) for h, v in zip(hdr, c)}
rng = np.random.default_rng(0)
def boot(d):
    d = np.asarray(d, float); d = d[~np.isnan(d)]
    if len(d) == 0: return 'n/a'
    b = np.array([rng.choice(d, len(d)).mean() for _ in range(4000)])
    return f'{d.mean():+7.2f} [{np.percentile(b, 2.5):+7.2f},{np.percentile(b, 97.5):+7.2f}] P(<0) {np.mean(b < 0):.2f} lower {int((d < 0).sum())}/{len(d)}'
def met(tag):
    r = R.get(tag)
    if r is None: return None
    m = dict(cov=r['cov'], pen=r['pen'], falls=r['falls'], mindrop=r['mindrop'], inview=r['inview'], search=100 - r['locked'], on_target=r.get('on_target', np.nan), skip=r.get('skip', np.nan))
    for tv in ('v', 'v19'):
        fz = f'{N}/t34/frames_{tag}_live_v.npz' if tv == 'v' else f'{N}/t34/truth/frames_{tag}_live_v19.npz'
        sc = f'{N}/t34/runs/{tag}.score_live_v_h.json' if tv == 'v' else f'{N}/t34/truth/out/{tag}.score_live_v19_h.json'
        if not (os.path.exists(fz) and os.path.exists(sc)): continue
        st = m17.stats(fz, sc); x = '' if tv == 'v' else '19'
        if tv == 'v19':
            Q = np.load(fz); Tz = np.load(f'{N}/t34/truth/{tag}.truth19.npz'); n = len(Q['vis']); sp = Tz['speed'][:n]; tt = Tz['sim_t'][:n]
            ss = np.zeros(n); t0 = None
            for i in range(n):
                if sp[i] <= 0.1: t0 = tt[i] if t0 is None else t0; ss[i] = tt[i] - t0
                else: t0 = None
            mk = Q['vis'] & (ss < 3.0); m['kept3'] = 100 * Q['on'][mk].mean() if mk.any() else np.nan
        m.update({'kept' + x: st['kept'], 'vw' + x: 100 * st['vw'] / max(st['tv'], 1), 'awt' + x: 100 * st['aw'] / max(st['trk'], 1),
                  'trk' + x: 100 * st['trk'] / st['n'], 'aw' + x: st['aw'], 'tv' + x: st['tv'], 'vwn' + x: st['vw']})
    return m
K = ['kept3', 'kept19', 'vw19', 'awt19', 'trk19', 'kept', 'vw', 'awt', 'cov', 'inview', 'search', 'on_target', 'mindrop', 'pen', 'falls', 'skip']
for A in ARMS:
    rows = [(s, met(f'{B}_l_s{s}'), met(f'{A}_l_s{s}')) for s in S]
    rows = [(s, b, a) for s, b, a in rows if b and a]
    print(f'\n== {A} - {B}  n seeds {len(rows)}: ' + ' '.join(str(s) for s, _, _ in rows))
    for k in K:
        b = np.array([x.get(k, np.nan) for _, x, _ in rows], float); a = np.array([x.get(k, np.nan) for _, _, x in rows], float)
        print(f'{k:9s} base {np.nanmean(b):7.2f}  {A} {np.nanmean(a):7.2f}  d {boot(a - b)}  per-seed b/a ' + ' '.join(f'{bi:.1f}/{ai:.1f}' for bi, ai in zip(b, a)))
    D = {}
    for k in ('awt19', 'kept3', 'vw19'):
        d = np.array([a.get(k, np.nan) - b.get(k, np.nan) for _, b, a in rows]); d = d[~np.isnan(d)]
        bs = np.array([rng.choice(d, len(d)).mean() for _ in range(4000)]); D[k] = (d.mean(), np.percentile(bs, 2.5), np.percentile(bs, 97.5))
    fb = sum(b['falls'] for _, b, _ in rows); fa = sum(a['falls'] for _, _, a in rows); pb = sum(b['pen'] for _, b, _ in rows); pa = sum(a['pen'] for _, _, a in rows)
    c1 = D['awt19'][2] < 5; c2 = D['kept3'][1] > -5; c3 = fa <= fb and pa <= pb   # T34 online non-inferiority rule (fixed before results)
    print(f"RULE(T34 non-inferiority) AW/trk {D['awt19'][0]:+.1f} [{D['awt19'][1]:+.1f},{D['awt19'][2]:+.1f}] (CI upper < +5: {c1}) | kept3 {D['kept3'][0]:+.1f} [{D['kept3'][1]:+.1f},{D['kept3'][2]:+.1f}] (CI lower > -5: {c2}) | falls {fb}->{fa} pen {pb}->{pa} (no extra: {c3}; extra ones must be checked for tracking cause) -> {'PASS' if c1 and c2 and c3 else ('PASS-IF-PEN-NOT-TRACKING' if c1 and c2 else 'FAIL')}")
    for x in ('', '19'):
        tb = sum(r[1].get('tv' + x, 0) for r in rows); wb = sum(r[1].get('vwn' + x, 0) for r in rows)
        ta = sum(r[2].get('tv' + x, 0) for r in rows); wa = sum(r[2].get('vwn' + x, 0) for r in rows)
        print(f'pooled vis-wrong (truth v{x or ""}): base {100*wb/max(tb,1):.1f}% ({wb}/{tb})  {A} {100*wa/max(ta,1):.1f}% ({wa}/{ta})')
