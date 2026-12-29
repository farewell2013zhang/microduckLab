"""t7r/anal_r.py TAG SUF: FU frames by source (h / e / p / coast) vs truth (frames npz of score_r): visible on / wrong,
hidden predicting ok / bad; lock episodes by the source that adopted them (good = on > 50 % of visible frames)."""
import sys, json, numpy as np
from collections import Counter, defaultdict
tag, suf = sys.argv[1], sys.argv[2]
O = '/Users/samsung-pc/MicroduckLab/nav_work/nav/t7r/out'
R = [json.loads(l) for l in open(f'{O}/{tag}.trk_aligned_FU{suf}.jsonl')]
z = np.load(f'{O}/frames_{tag}_aligned_FU{suf}.npz'); trk, vis, on, herr = z['trk'], z['vis'], z['on'], z['herr']
src = np.array([r['src'] or '-' for r in R]); fps = 16.67
print('src  vis_on_s vis_wrong_s hid_ok_s hid_bad_s')
for s in ('h', 'e', 'p', 'coast'):
    m = trk & (src == s)
    print('%-5s %7.1f %7.1f %7.1f %7.1f' % (s, (m & vis & on).sum() / fps, (m & vis & ~on).sum() / fps, (m & ~vis & (herr <= 10)).sum() / fps, (m & ~vis & ~(herr <= 10)).sum() / fps))
eps = []; i = 0; n = len(R)
while i < n:
    if trk[i]:
        j = i
        while j < n and trk[j]: j += 1
        v = vis[i:j]; good = on[i:j][v].mean() > 0.5 if v.any() else None
        eps.append(dict(a=i, dur=(j - i) / fps, new=R[i]['fu'].get('new'), good=good, wrong_s=(vis[i:j] & ~on[i:j]).sum() / fps,
                        srcs=Counter(src[i:j])))
        i = j
    else: i += 1
agg = defaultdict(lambda: [0, 0.0, 0.0])
for e in eps:
    k = (e['new'], e['good']); agg[k][0] += 1; agg[k][1] += e['dur']; agg[k][2] += e['wrong_s']
for k, v in sorted(agg.items(), key=str): print('adopt', k, 'n', v[0], 'dur %.1f s, vis-wrong %.1f s' % (v[1], v[2]))
for e in sorted(eps, key=lambda e: -e['wrong_s'])[:10]: print('  worst', e['a'], '%.1fs' % e['dur'], e['new'], e['good'], 'wrong %.1fs' % e['wrong_s'], dict(e['srcs']))
