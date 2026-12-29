# t8 copy of t7o/anal_o.py (t8/runs, TRUTH=v score files)
"""t7o/anal_o.py TAG [TAG...]: design 055 T7o - what follow got from the real tracker (vnav-twin log follow.real) and what
the head / body did during the wrong locks of t7o/score_ho.py (runs/TAG.score_live_v_h.json).
Per run: follow rows, locked %, observations used, used observations on the target (truth: mover in view and
|obs bearing - true body bearing| <= max(10 deg, box half-angle)), latency render -> used (ms), wrong episodes: duration,
used obs in them, follow acts, head: |head cmd - wrong bearing| vs |head cmd - true bearing| (median rad; the head
aimed at the wrong point if the first is smaller), body travel (m, truth) during the episode."""
import sys, json, math, numpy as np
RUNS = '/Users/samsung-pc/MicroduckLab/nav_work/nav/t13a/runs'
wrap = lambda a: (a + math.pi) % (2 * math.pi) - math.pi
for tag in sys.argv[1:]:
    R = [json.loads(l) for l in open(f'{RUNS}/{tag}.jsonl') if '"follow"' in l]
    R = [r for r in R if r.get('follow')]
    t = np.array([r['sim_t0'] for r in R]); fo = [r['follow'] for r in R]
    re = [f.get('real') or {} for f in fo]
    used = np.array([bool(x.get('used')) for x in re]); locked = np.array([bool(f.get('locked')) for f in fo])
    inv = np.array([bool(f.get('in_view')) for f in fo])
    ok = np.zeros(len(R), bool); berr = np.full(len(R), np.nan)
    for i, f in enumerate(fo):
        if used[i] and f.get('obs'):
            d = f['dist_t']; tol = max(math.radians(10), math.atan2(0.25, max(d, 0.1)))
            berr[i] = abs(wrap(f['obs']['b'] - f['brg_t']))
            ok[i] = inv[i] and berr[i] <= tol
    lat = np.array([x['lat_ms'] for x in re if x.get('used')])
    lat_all = np.array([x['lat_ms'] for x in re if 'lat_ms' in x])
    proc = np.array([x['proc_ms'] for x in re if x.get('used')])
    print(f'== {tag}: follow rows {len(R)}, locked {100 * locked.mean():.1f}%, truth in view {100 * inv.mean():.1f}%, obs used {used.sum()}, '
          f'on target {ok.sum()} ({100 * ok.sum() / max(used.sum(), 1):.1f}%), used while target in view {100 * (used & inv).sum() / max(inv.sum(), 1):.1f}% of in-view rows')
    if len(lat):
        print(f'   latency render -> follow uses it: p5/50/95 {np.percentile(lat, [5, 50, 95]).round(1)} ms (all rows {np.percentile(lat_all, [50, 95]).round(1)}); '
              f'render -> sidecar output {np.percentile(proc, [5, 50, 95]).round(1)} ms; correct-obs bearing err p50/p90 deg '
              f'{np.degrees(np.nanpercentile(berr[ok], [50, 90])).round(1) if ok.any() else "-"}')
    try:
        S = json.load(open(f'{RUNS}/{tag}.score_live_v_h.json'))
    except FileNotFoundError:
        continue
    acts = {}; aim_wrong = 0; n = 0; travel = []; usedw = 0; durs = []
    for w in S['wrong']['list']:
        a, b = w['t'], w['t'] + w['dur']
        k = np.nonzero((t >= a) & (t <= b + 0.1))[0]
        if not len(k): continue
        n += 1; durs.append(w['dur'])
        for i in k: acts[fo[i].get('act', '-')] = acts.get(fo[i].get('act', '-'), 0) + 1
        usedw += int(used[k].sum())
        hw, ht = [], []
        for i in k:
            f = fo[i]; h = f.get('head') or {}
            if f.get('obs') and 'cmd' in h:
                hw.append(abs(wrap(h['cmd'] - f['obs']['b']))); ht.append(abs(wrap(h['cmd'] - f['brg_t'])))
        if hw and np.median(hw) < np.median(ht): aim_wrong += 1
        tr = [r['cs']['trunk'] for r in (R[i] for i in k) if r.get('cs') and r['cs'].get('trunk')]
        travel.append(float(np.sum(np.hypot(*np.diff(np.array(tr)[:, :2], axis=0).T))) if len(tr) > 1 else 0.0)
    tot = sum(acts.values()) or 1
    print(f'   wrong episodes {n} ({sum(durs):.1f} s, median {np.median(durs) if durs else 0:.2f} s): used obs in them {usedw}, head aimed at the wrong point in {aim_wrong}/{n}, '
          f'body travel median {np.median(travel) if travel else 0:.2f} m max {max(travel) if travel else 0:.2f}; acts ' + ', '.join(f'{k} {100 * v / tot:.0f}%' for k, v in sorted(acts.items(), key=lambda x: -x[1])))
