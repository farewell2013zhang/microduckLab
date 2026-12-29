"""t8/why_8_sum.py: tables for design 055 §41 from t8/why_8.json."""
import json, numpy as np
R = json.load(open('/Users/samsung-pc/MicroduckLab/nav_work/nav/t8/why_8.json'))
rng = np.random.default_rng(0)
def grp(p): return [r for r in R if r['tag'].startswith(p + '_')]
G = {'t8r': grp('t8r'), 't8r0': grp('t8r0'), 't8rn': grp('t8rn'), 'online_all': grp('t8r') + grp('t8r0') + grp('t8rn'),
     'off_plain(t7r)': grp('t7r'), 'off_tex(t7t)': grp('t7t')}
TY = ['fresh', 'relock', 'switch', 'slide', 'hidden']
def stats(rs):
    b = lambda k: sum(r['base'][k] for r in rs)
    S = [s for r in rs for s in r['segs']]
    wo = [s for s in S]  # all wrong segments
    d = dict(vw_pooled=100 * b('vw') / b('tv'), vw_mean=np.mean([100 * r['base']['vw'] / max(r['base']['tv'], 1) for r in rs]),
             fast_all=100 * np.mean([r['base']['fast_all'] for r in rs]),
             fast_vis=100 * sum(r['base']['fast_vis'] * r['base']['vis'] for r in rs) / b('vis'),
             fast_tv=100 * b('tv_fast') / b('tv'),
             vw_in_fast=100 * b('vw_fast') / max(b('tv_fast'), 1), vw_in_slow=100 * (b('vw') - b('vw_fast')) / max(b('tv') - b('tv_fast'), 1),
             onsets=b('n_onsets'), onsets_fast=100 * b('onsets_fast') / b('n_onsets'), onsets_fast3=100 * b('onsets_fast3') / b('n_onsets'),
             ok_onsets=b('onsets_ok'), ok_onsets_fast=100 * b('onsets_ok_fast') / max(b('onsets_ok'), 1),
             ok_onsets_fast3=100 * b('onsets_ok_fast3') / max(b('onsets_ok'), 1),
             wrong_segs=len(S), wrong_fast=100 * np.mean([s['fast'] for s in S]), wrong_fast3=100 * np.mean([s['fast3'] for s in S]),
             wrong_vis_segs=sum(s['nvw'] > 0 for s in S),
             wrong_vis_fast=100 * np.mean([s['fast'] for s in S if s['nvw'] > 0]), wrong_vis_fast3=100 * np.mean([s['fast3'] for s in S if s['nvw'] > 0]),
             wf_new=100 * np.mean([s['fast'] for s in S if s['ty'] in ('fresh', 'relock')]))
    tot = sum(s['nvw'] for s in S)
    d['types'] = {t: (sum(s['ty'] == t for s in S), sum(s['ty'] == t and s['nvw'] > 0 for s in S), sum(s['nvw'] for s in S if s['ty'] == t),
                      100 * sum(s['nvw'] for s in S if s['ty'] == t) / max(tot, 1), 100 * np.mean([s['fast'] for s in S if s['ty'] == t]) if any(s['ty'] == t for s in S) else np.nan)
                  for t in TY}
    d['vw_frames'] = tot
    # top-heaviness: share of visible-wrong frames in segments >= 5 s
    fps = rs[0]['base']['fps']
    d['vw_in_ge5s'] = 100 * sum(s['nvw'] for s in S if s['n'] >= 5 * fps) / max(tot, 1)
    d['vw_in_top10'] = 100 * sum(sorted([s['nvw'] for s in S])[-10:]) / max(tot, 1)
    return d
def boot(rs, f, B=2000):
    v = [f([rs[j] for j in rng.integers(0, len(rs), len(rs))]) for _ in range(B)]
    return np.percentile(v, [5, 95])
for k, rs in G.items():
    d = stats(rs)
    print(f'== {k} (n={len(rs)})  vis-wrong pooled {d["vw_pooled"]:.1f} / per-run mean {d["vw_mean"]:.1f}; vw frames {d["vw_frames"]}; in >=5 s segs {d["vw_in_ge5s"]:.0f}%; top10 segs {d["vw_in_top10"]:.0f}%')
    print(f'   fast-turn share: all frames {d["fast_all"]:.0f}%, vis {d["fast_vis"]:.0f}%, track&vis {d["fast_tv"]:.0f}% | vis-wrong in fast {d["vw_in_fast"]:.1f}% vs slow {d["vw_in_slow"]:.1f}%')
    print(f'   lock onsets {d["onsets"]}: fast {d["onsets_fast"]:.0f}% (lag3 {d["onsets_fast3"]:.0f}%); correct onsets {d["ok_onsets"]}: fast {d["ok_onsets_fast"]:.0f}% (lag3 {d["ok_onsets_fast3"]:.0f}%)')
    print(f'   wrong segs {d["wrong_segs"]}: fast {d["wrong_fast"]:.0f}% (lag3 {d["wrong_fast3"]:.0f}%); with visible-wrong frames {d["wrong_vis_segs"]}: fast {d["wrong_vis_fast"]:.0f}% (lag3 {d["wrong_vis_fast3"]:.0f}%); new-lock wrong fast {d["wf_new"]:.0f}%')
    for t, (c, cv, nvw, sh, fs) in d['types'].items():
        print(f'   {t:7s} segs {c:4d} (vis {cv:4d})  vis-wrong frames {nvw:6d} = {sh:5.1f}%  fast at onset {fs:.0f}%')
    if len(rs) >= 5:
        st = lambda x: stats(x)
        r1 = boot(rs, lambda x: (lambda d: d['wrong_vis_fast'] / d['fast_tv'])(stats(x)), 500)
        r2 = boot(rs, lambda x: (lambda d: d['vw_in_fast'] / max(d['vw_in_slow'], 1e-9))(stats(x)), 500)
        r3 = boot(rs, lambda x: (lambda d: d['wf_new'] / max(d['ok_onsets_fast'], 1e-9))(stats(x)), 500)
        print(f'   ratios: wrong-vis-onset fast / track&vis fast = {d["wrong_vis_fast"] / d["fast_tv"]:.2f} [90% boot over runs {r1[0]:.2f}-{r1[1]:.2f}];'
              f' vis-wrong fast/slow = {d["vw_in_fast"] / d["vw_in_slow"]:.2f} [{r2[0]:.2f}-{r2[1]:.2f}];'
              f' new-lock wrong fast / correct-onset fast = {d["wf_new"] / d["ok_onsets_fast"]:.2f} [{r3[0]:.2f}-{r3[1]:.2f}]')
# per-run vis-wrong and top segment
print('per run: tag vw% fast_tv% top-seg(i,type,nvw,s)')
for r in R:
    S = sorted(r['segs'], key=lambda s: -s['nvw'])
    print(' ', r['tag'], round(100 * r['base']['vw'] / max(r['base']['tv'], 1), 1), round(100 * r['base']['tv_fast'] / max(r['base']['tv'], 1)),
          [(s['i'], s['ty'], s['nvw'], round(s['n'] / r['base']['fps'], 1)) for s in S[:3]])
