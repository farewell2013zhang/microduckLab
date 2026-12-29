# nav behaviour during wrong-lock segments: python navseg.py TAG MIN_AW
import sys, json, numpy as np, collections, bisect
tag = sys.argv[1]; mn = int(sys.argv[2])
S = json.load(open(f'/Users/samsung-pc/MicroduckLab/nav_work/nav/t19/t18why/seg_{tag}.json'))
R = [json.loads(l) for l in open(f'/Users/samsung-pc/MicroduckLab/nav_work/nav/t18/runs/{tag}.jsonl') if '"d_odom"' in l[:20000]]
R = [d for d in R if d.get('sim_t')]; ts = [d['sim_t'] for d in R]
K = [json.loads(l) for l in open(f'/Users/samsung-pc/MicroduckLab/nav_work/nav/t18/runs/{tag}.trk_live.jsonl')]
tot = collections.Counter()
for lid, s in sorted(S.items(), key=lambda x: -x[1]['aw']):
    if s['aw'] < mn: continue
    W = R[bisect.bisect_left(ts, s['t0']):bisect.bisect_right(ts, s['t1'])]
    acts = collections.Counter(str((d.get('follow') or {}).get('act')).split('(')[0] for d in W)
    modes = collections.Counter(d['mode'].split(' ')[0] for d in W)
    dist = [(d.get('follow') or {}).get('dist_t') for d in W]; dist = [x for x in dist if x is not None]
    tr = [d['truth'] for d in W]; walked = sum(np.hypot(tr[i+1][0]-tr[i][0], tr[i+1][1]-tr[i][1]) for i in range(len(tr)-1)) if len(tr) > 1 else 0
    turned = sum(abs(np.angle(np.exp(1j*(tr[i+1][2]-tr[i][2])))) for i in range(len(tr)-1)) if len(tr) > 1 else 0
    # end: state right after the segment
    nxt = K[s['f1'] + 1] if s['f1'] + 1 < len(K) else None
    used = sum(bool(((d.get('follow') or {}).get('real') or {}).get('used')) for d in W)
    print(f" id{lid} AW {s['aw']} t{s['t0']:.0f}-{s['t1']:.0f} walk {walked:.2f} m turn {np.degrees(turned):.0f} deg acts {dict(acts)} modes {dict(modes.most_common(3))} used {used}/{len(W)} truth-dist {np.median(dist) if dist else -1:.1f} next {nxt and (nxt['st'], nxt.get('tr'))}")
