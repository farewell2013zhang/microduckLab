"""t42b/stats42b.py TAG [TAG..]: copy of t42/stats42.py for T42b (labels per decision incl. spot-ban classes: banned (spot same),
bpass (only untestable spots hit -> no ban), chg:RES (spot changed -> judged: ok=move / rej=still / unk=cannot tell / timeout / replaced)).
Orig doc: t42/stats42.py TAG [TAG..]: fixation statistics of online T42 runs. Candidates from t34/runs/TAG.live.jsonl.fx42.json (sidecar
records) and the live rows; truth label of each candidate at its decision (lock point inside the truth box +-15 px, target in view,
not cannot-tell; t34/truth/TAG.truth19.npz, rows matched by render sim time); controller fixations from the nav log follow 'fix';
time to first right lock (t34/truth/frames_TAG_live_v19.npz trk & on). Prints one line per tag + pooled; json to t42/res/stats_TAGS.json.
Also lists the candidates to draw (right rejected / wrong confirmed or reported) -> t42/res/draw_list.json."""
import sys, json, numpy as np
from collections import Counter, defaultdict
N = '/Users/samsung-pc/MicroduckLab/nav_work/nav'
ALL = defaultdict(Counter); REL = {}; BZ = []; DUR = []; DRAW = []; OUT = {}
for tag in sys.argv[1:]:
    S = json.load(open(f'{N}/t34/runs/{tag}.live.jsonl.fx42.json')) if False else None
    import os
    p = f'{N}/t34/runs/{tag}.fx42.json'
    S = json.load(open(p))
    Tz = np.load(f'{N}/t34/truth/{tag}.truth19.npz'); ts = Tz['sim_t']
    rows = defaultdict(list)
    for L in open(f'{N}/t34/runs/{tag}.live.jsonl'):
        r = json.loads(L)
        if r.get('sim_t') is not None and r.get('u') is not None: rows[r['id']].append(r)
    def lab(r):
        j = int(np.clip(np.searchsorted(ts, r['sim_t']), 0, len(ts) - 1))
        if Tz['amb'][j] > 0 or Tz['unk19'][j] > 0: return '?', j
        if Tz['inview'][j] <= 0 or not np.isfinite(Tz['x0'][j]): return 'F', j
        ok = Tz['x0'][j] - 15 <= r['u'] <= Tz['x1'][j] + 15 and Tz['y0'][j] - 15 <= r['v'] <= Tz['y1'][j] + 15
        if not ok: return 'F', j
        if Tz['x1'][j] - Tz['x0'][j] > 360 or Tz['y1'][j] - Tz['y0'][j] > 640: return 'H', j   # huge box (target touching): label unreliable, never 'right'
        if Tz['speed'][j] > 0.05: return 'Tm', j   # right lock on a moving target
        # stopped target (user 2026-12-18): right only if stopped < 3 s AND seen moving (in view, > 0.05 m/s) >= 0.5 s within the 3 s before
        # it stopped; otherwise not a target ('NT': neither right nor wrong)
        ss = float(Tz['still_s'][j])
        if not np.isfinite(ss) or ss >= 3.0: return 'NT', j
        t_stop = ts[j] - ss; k = (ts >= t_stop - 3.0) & (ts < t_stop) & (Tz['inview'] > 0) & (Tz['speed'] > 0.05)
        seen = float(np.sum(np.diff(ts, prepend=ts[0])[k]))
        return ('Ts' if seen >= 0.5 else 'NT'), j
    C = Counter()
    for c in S['recs']:
        rr = [r for r in rows.get(c['id'], []) if r['sim_t'] <= c['t1'] + 1e-6]
        if not rr: C[c['res'] + '_nolab'] += 1; continue
        l, j = lab(rr[-1]); C[f"{c['res']}_{l}"] += 1; REL[(tag, c['id'], c['res'])] = l
        if c.get('src') == 'chg': C[f"chg:{c['res']}_{l}"] += 1
        if c['res'] not in ('banned', 'bpass', 'wasban'): DUR.append(c['t1'] - c['t0'])
        if (c['res'] in ('rej', 'banned') and l == 'Tm') or (c['res'] in ('ok', 'unk', 'timeout') and l == 'F' and c.get('src') == 'chg') or (c['res'] == 'bpass' and l == 'F'):
            # how long the reported lock then lived
            after = [r for r in rows.get(c['id'], []) if r['sim_t'] > c['t1'] and r['st'] == 'track']
            DRAW.append(dict(tag=tag, id=c['id'], res=c['res'], lab=l, t0=c['t0'], t1=c['t1'], sim_t=rr[-1]['sim_t'], u=rr[-1]['u'], v=rr[-1]['v'],
                             bb=rr[-1].get('bb'), after_s=round(len(after) / 15.0, 2), score=c.get('score'), src=c.get('src'), hit=c.get('hit') or c.get('spots')))
    # episodes of right removals (coordinator 2026-12-18): merge rej/banned of the same class within 3 s and 10 deg of the previous one
    for cl in ('Tm', 'Ts', 'H'):
        ev = sorted([(c['t0'], c.get('wy')) for c in S['recs'] if c['res'] in ('rej', 'banned') and REL.get((tag, c['id'], c['res'])) == cl])
        ne = 0; lt = None; lw = None
        for t0, wy in ev:
            if lt is None or t0 - lt > 3.0 or wy is None or lw is None or abs((wy - lw + 180) % 360 - 180) > 10: ne += 1
            lt, lw = t0, wy
        C[f'remove_ep_{cl}'] += ne
    # controller fixations
    fx_ids = set(); fx_fr = 0; nfr = 0; tprev = None; fx_t = 0.0
    for L in open(f'{N}/t34/runs/{tag}.jsonl'):
        try: r = json.loads(L)
        except Exception: continue
        f = r.get('follow')
        if not isinstance(f, dict): continue
        nfr += 1
        if 'fix' in f: fx_ids.add(f['fix']['id']); fx_fr += 1
    Q = np.load(f'{N}/t34/truth/frames_{tag}_live_v19.npz'); k = np.flatnonzero(Q['trk'] & Q['on'])
    first = float(ts[k[0]] - ts[0]) if len(k) else float('nan')
    for kk, v in C.items(): ALL['pool'][kk] += v
    for kk, v in S['n'].items(): ALL['n'][kk] += v
    if S.get('bz_ms'): BZ.append(S['bz_ms'])
    OUT[tag] = dict(n=S['n'], bz_ms=S.get('bz_ms'), lab=dict(C), ctrl_fix_ids=len(fx_ids), ctrl_fix_share=round(fx_fr / max(nfr, 1), 4), first_right_s=round(first, 1))
    print(tag, 'sidecar', S['n'], 'bz_ms', S.get('bz_ms'), '| labelled', dict(sorted(C.items())), '| controller fixations', len(fx_ids), f'({100 * fx_fr / max(nfr, 1):.1f} % of nav frames)', '| first right lock', round(first, 1), 's')
D = np.array(DUR) if DUR else np.zeros(1)
print('pooled sidecar', dict(ALL['n'])); print('ban test ms per frame (per-run p50 / p90 / max):', [(b['p50'], b['p90'], b['max']) for b in BZ])
print('pooled', dict(sorted(ALL['pool'].items())), f'| candidate duration s: median {np.median(D):.2f} p90 {np.percentile(D, 90):.2f} n {len(DUR)}')
nm = '_'.join(sorted(set(t.split('_')[0] for t in sys.argv[1:])))
json.dump(dict(tags=OUT, pool=dict(ALL['pool']), dur_med=float(np.median(D))), open(f'{N}/t42b/res/stats_{nm}.json', 'w'))
json.dump(DRAW, open(f'{N}/t42b/res/draw_list_{nm}.json', 'w'))
print('to draw', len(DRAW), '->', f't42b/res/draw_list_{nm}.json')
