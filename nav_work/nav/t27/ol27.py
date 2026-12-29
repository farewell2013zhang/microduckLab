"""t27/ol27.py SEEDS: T27 open-loop vs closed-loop. On the 12 BASE online recordings (t27/runs/t27b_l_sS) the offline tracker
(trk_r27, logged robot-side steps, fresh net cache t27/olcache shared by both arms) was replayed with T27 off (suffix olb) and m3 (olm),
scored TRUTH=v19 by score_ol27.py (t27/truth). Prints
 (1) reproduction: replay-off rows vs the online base rows (runs/TAG.trk_live.jsonl): state agreement, lock point agreement, metric diffs;
 (2) three gains m3 - c3 with seed-bootstrap 95% CI (4000, seed 0): offline tuning (res/fin27.txt RES lines), open-loop (olm - olb on the
     online base recordings), closed-loop online (t27v - t27b live scores, same metric code as finl27)."""
import sys, json, re, os, numpy as np
N = '/Users/samsung-pc/MicroduckLab/nav_work/nav'; T = f'{N}/t27'; sys.path.insert(0, T)
import m17
OLS = os.environ.get('OLS', ''); S = [int(x) for x in sys.argv[1].split(',')]


def met(fz, sc, tz):
    st = m17.stats(fz, sc); Q = np.load(fz); Tz = np.load(tz); n = len(Q['vis']); sp = Tz['speed'][:n]; tt = Tz['sim_t'][:n]
    ss = np.zeros(n); t0 = None
    for i in range(n):
        if sp[i] <= 0.1: t0 = tt[i] if t0 is None else t0; ss[i] = tt[i] - t0
        else: t0 = None
    mk = Q['vis'] & (ss < 3.0)
    return dict(kept3=100 * Q['on'][mk].mean() if mk.any() else np.nan, kept=st['kept'], vw=100 * st['vw'] / max(st['tv'], 1),
                awt=100 * st['aw'] / max(st['trk'], 1), trk=100 * st['trk'] / st['n'], aw=st['aw'], n=st['n'])


def live(tag): return met(f'{T}/truth/frames_{tag}_live_v19.npz', f'{T}/truth/out/{tag}.score_live_v19_h.json', f'{T}/truth/{tag}.truth19.npz')
def ol(tag, a): return met(f'{T}/ol/sc/frames_{tag}_rp_{a}_v19.npz', f'{T}/ol/sc/out/{tag}.score_rp_{a}_v19_h.json', f'{T}/truth/{tag}.truth19.npz')


rng = np.random.default_rng(0)
def boot(d):
    d = np.asarray(d, float); d = d[~np.isnan(d)]
    b = np.array([rng.choice(d, len(d)).mean() for _ in range(4000)])
    return d.mean(), np.percentile(b, 2.5), np.percentile(b, 97.5), d


K = ('awt', 'kept3', 'kept', 'vw', 'trk')
print('== (1) reproduction: replay off (olb) vs online base rows, same recordings')
print(f"{'tag':14s} {'frames':>6s} {'st same%':>8s} {'trk both':>8s} {'uv<=2px%':>8s} | " + ' '.join(f'{k}: live/olb' for k in K))
Dr = {k: [] for k in K}; agg = np.zeros(4)
for s in S:
    tag = f't27b_l_s{s}'
    L = [json.loads(l) for l in open(f'{T}/runs/{tag}.trk_live.jsonl')]; O = [json.loads(l) for l in open(f'{T}/ol/out/{tag}.trk_rp_olb{OLS}.jsonl')]
    n = min(len(L), len(O)); same = sum(L[i]['st'] == O[i]['st'] for i in range(n))
    both = [i for i in range(n) if L[i]['st'] == 'track' and O[i]['st'] == 'track']
    near = sum(1 for i in both if L[i]['u'] is not None and O[i]['u'] is not None and np.hypot(L[i]['u'] - O[i]['u'], L[i]['v'] - O[i]['v']) <= 2)
    agg += [n, same, len(both), near]
    a, b = live(tag), ol(tag, 'olb' + OLS)
    for k in K: Dr[k].append(b[k] - a[k])
    print(f"{tag:14s} {n:6d} {100*same/n:8.1f} {100*len(both)/n:8.1f} {100*near/max(len(both),1):8.1f} | " + ' '.join(f'{a[k]:5.1f}/{b[k]:5.1f}' for k in K))
print(f"pooled: state same {100*agg[1]/agg[0]:.1f}%, both tracking {100*agg[2]/agg[0]:.1f}% of frames, lock points within 2 px {100*agg[3]/max(agg[2],1):.1f}% of those")
for k in K:
    m, lo, hi, d = boot(Dr[k]); print(f'olb - live {k:6s} mean {m:+6.2f} [{lo:+6.2f},{hi:+6.2f}]  |d| max {np.abs(d).max():.2f}')

print('\n== (2) three gains m3 - c3 (mean [95% CI], n better / n)')
G = {}
fin = open(f'{T}/res/fin27.txt').read()
for k, kk in (('awt', 'aw'), ('kept3', 'kept3'), ('kept', 'kept'), ('vw', 'vw')):
    m = re.search(rf'RES m3-c3r? +{kk} +mean ([+-][\d.]+) \[([+-][\d.]+),([+-][\d.]+)\] better (\d+)/12', fin)
    G[('offline', k)] = f'{float(m.group(1)):+.2f} [{float(m.group(2)):+.2f},{float(m.group(3)):+.2f}] {m.group(4)}/12' if m else 'n/a'
for name, fa, fb in (('open-loop', lambda s: ol(f't27b_l_s{s}', 'olm' + OLS), lambda s: ol(f't27b_l_s{s}', 'olb' + OLS)),
                     ('closed-loop', lambda s: live(f't27v_l_s{s}'), lambda s: live(f't27b_l_s{s}'))):
    A = [fa(s) for s in S]; B = [fb(s) for s in S]
    for k in K:
        m, lo, hi, d = boot([a[k] - b[k] for a, b in zip(A, B)]); good = int(((d > 0) if k.startswith('kept') else (d < 0)).sum())
        G[(name, k)] = f'{m:+.2f} [{lo:+.2f},{hi:+.2f}] {good}/{len(d)}'
        G[(name, k + '_base')] = np.mean([b[k] for b in B]); G[(name, k + '_arm')] = np.mean([a[k] for a in A])
    if name == 'open-loop':
        print('open-loop per seed AW/trk olb/olm, kept3 olb/olm: ' + ' '.join(f's{s} {b["awt"]:.1f}/{a["awt"]:.1f},{b["kept3"]:.1f}/{a["kept3"]:.1f}' for s, a, b in zip(S, A, B)))
        print(f'open-loop AW frames olb {sum(b["aw"] for b in B)} -> olm {sum(a["aw"] for a in A)}')
print(f"{'gain':12s} " + ' | '.join(f'{k:30s}' for k in ('awt', 'kept3', 'kept', 'vw')))
for name in ('offline', 'open-loop', 'closed-loop'):
    print(f'{name:12s} ' + ' | '.join(f'{G.get((name, k), "n/a"):30s}' for k in ('awt', 'kept3', 'kept', 'vw')))
for name in ('open-loop', 'closed-loop'):
    print(f'{name} means base/m3: ' + ' '.join(f'{k} {G[(name, k + "_base")]:.1f}/{G[(name, k + "_arm")]:.1f}' for k in K))
