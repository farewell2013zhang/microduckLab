"""t18/fin18.py SEEDS: T18 online paired summary t18c (c3) vs t18x (c3 + DEC=d:20:2 + CONF=k:2:1), seed bootstrap 95% CI.
Nav columns from table_17.py per-run rows; AW/trk, vw, kept, trk% from m17.stats (frames npz + score json).
search % = 100 - follow 'locked' % (nav has no lock -> explore/search behaviour)."""
import sys, subprocess, re, numpy as np
sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/t18')
import m17
N = '/Users/samsung-pc/MicroduckLab/nav_work/nav'; S = [int(x) for x in sys.argv[1].split(',')]
out = subprocess.run([sys.executable, f'{N}/t18/table_17.py', 't18c,t18x', sys.argv[1]], capture_output=True, text=True).stdout
hdr = None; R = {}
for L in out.splitlines():
    c = [x.strip() for x in L.strip().strip('|').split('|')]
    if c and c[0] == 'run' and hdr is None: hdr = c
    elif hdr and c and re.match(r't18[cx]_l_s\d+$', c[0]):
        R[c[0]] = {h: (float(v) if re.match(r'^-?[\d.]+$', v) else np.nan) for h, v in zip(hdr, c)}
rng = np.random.default_rng(0)
def boot(d):
    d = np.asarray(d, float); d = d[~np.isnan(d)]
    if len(d) == 0: return 'n/a'
    b = [rng.choice(d, len(d)).mean() for _ in range(4000)]
    return f'{d.mean():+6.2f} [{np.percentile(b, 2.5):+6.2f},{np.percentile(b, 97.5):+6.2f}]'
rows = []
for s in S:
    a, b = R.get(f't18c_l_s{s}'), R.get(f't18x_l_s{s}')
    if a is None or b is None: continue
    m = {}
    for arm, r in (('c', a), ('x', b)):
        st = m17.stats(f'{N}/t18/frames_t18{arm}_l_s{s}_live_v.npz', f'{N}/t18/runs/t18{arm}_l_s{s}.score_live_v_h.json')
        m[arm] = dict(cov=r['cov'], pen=r['pen'], falls=r['falls'], inview=r['inview'], search=100 - r['locked'], kept=st['kept'],
                      vw=100 * st['vw'] / max(st['tv'], 1), awt=100 * st['aw'] / max(st['trk'], 1), trk=100 * st['trk'] / st['n'],
                      aw=st['aw'], on_target=r.get('on_target', np.nan))
    rows.append((s, m))
K = ['awt', 'aw', 'kept', 'vw', 'trk', 'cov', 'inview', 'search', 'on_target', 'pen', 'falls']
print(f'n seeds {len(rows)}: ' + ' '.join(str(s) for s, _ in rows))
for k in K:
    c = [m['c'][k] for _, m in rows]; x = [m['x'][k] for _, m in rows]
    print(f'{k:9s} c3 {np.nanmean(c):7.1f}  x {np.nanmean(x):7.1f}  x-c {boot(np.array(x) - np.array(c))}  per-seed c/x ' +
          ' '.join(f'{ci:.0f}/{xi:.0f}' for ci, xi in zip(c, x)))
