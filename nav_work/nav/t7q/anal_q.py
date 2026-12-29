"""t7q/anal_q.py TAG MODE: lock segments of the edge tracker vs truth (on / vis from score_q's frames npz): count, duration,
ever-on, drop reason, rotation rate at start; wrong-lock seconds split by how they ended."""
import sys, json, numpy as np
from collections import Counter, defaultdict
tag, mode = sys.argv[1], sys.argv[2]
K = [json.loads(l) for l in open(f'/Users/samsung-pc/MicroduckLab/nav_work/nav/t7q/out/{tag}.trk_{mode}.jsonl')]
Fz = np.load(f'/Users/samsung-pc/MicroduckLab/nav_work/nav/t7q/out/frames_{tag}_{mode}.npz')
trk, on, vis = Fz['trk'], Fz['on'], Fz['vis']
segs = []; i = 0; n = len(K)
while i < n:
    if trk[i]:
        j = i
        while j < n and trk[j]: j += 1
        why = K[j]['q'].get('drop') if j < n else 'end'
        segs.append(dict(a=i, b=j, dur=(j - i) / 16.67, on=on[i:j].mean(), vis=vis[i:j].mean(), why=why, rot=K[i]['q']['rot'], ever=on[i:j].any()))
        i = j
    else: i += 1
print('locks', len(segs), 'ever on', sum(s['ever'] for s in segs))
agg = defaultdict(lambda: [0, 0.0])
for s in segs:
    k = ('good' if s['on'] > 0.5 else 'bad', s['why']); agg[k][0] += 1; agg[k][1] += s['dur']
for k, v in sorted(agg.items(), key=lambda x: str(x[0])): print(k, v[0], round(v[1], 1), 's')
bad = [s for s in segs if s['on'] <= 0.5]
print('bad lock dur p50/p90', np.percentile([s['dur'] for s in bad], [50, 90]) if bad else None)
print('bad lock start rot p50/p90', np.percentile([s['rot'] for s in bad], [50, 90]) if bad else None, 'good', np.percentile([s['rot'] for s in segs if s['on'] > .5], [50, 90]) if len(bad) < len(segs) else None)
for s in sorted(bad, key=lambda s: -s['dur'])[:12]: print('  bad', s['a'], round(s['dur'], 1), s['why'], round(s['rot']), 'vis%', round(100 * s['vis']))
