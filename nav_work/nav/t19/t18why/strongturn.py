# strong-frame rate of wrong (off-target) locks vs on-target, robot turning in place vs not
import sys, json, bisect, numpy as np
for tag in sys.argv[1:]:
    R = [json.loads(l) for l in open(f'/Users/samsung-pc/MicroduckLab/nav_work/nav/t18/runs/{tag}.jsonl') if '"d_odom"' in l[:20000]]
    R = [d for d in R if d.get('sim_t')]; ts = [d['sim_t'] for d in R]
    K = [json.loads(l) for l in open(f'/Users/samsung-pc/MicroduckLab/nav_work/nav/t18/runs/{tag}.trk_live.jsonl')]
    Z = np.load(f'/Users/samsung-pc/MicroduckLab/nav_work/nav/t18/frames_{tag}_live_v.npz'); on = Z['on']
    C = {}
    prev = None
    for i, k in enumerate(K[:len(on)]):
        tr = k.get('tr') or []
        if k['st'] in ('track', 'observe') and len(tr) >= 3 and not isinstance(tr[0], str):
            if prev is not None and tr[0] == prev[0] + 1:
                j = min(bisect.bisect_left(ts, k['sim_t']), len(R) - 1); d = R[j]
                turning = abs(d['vyaw']) > 0.5 and abs(d['vx']) < 0.05
                key = ('on' if on[i] else 'wrong', 'turn' if turning else 'other')
                c = C.setdefault(key, [0, 0]); c[0] += 1; c[1] += tr[1] - prev[1]
            prev = tr
        else: prev = None
    print(tag, ' '.join(f"{a}/{b}: strong {100*c[1]/max(c[0],1):.0f}% of {c[0]} net frames;" for (a, b), c in sorted(C.items())))
