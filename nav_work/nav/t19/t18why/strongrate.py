# strong share of net frames by camera yaw rate (truth cyaw), on-target vs wrong locks
import sys, json, numpy as np
for tag in sys.argv[1:]:
    K = [json.loads(l) for l in open(f'/Users/samsung-pc/MicroduckLab/nav_work/nav/t18/runs/{tag}.trk_live.jsonl')]
    Z = np.load(f'/Users/samsung-pc/MicroduckLab/nav_work/nav/t18/runs/{tag}.truth.npz'); F = np.load(f'/Users/samsung-pc/MicroduckLab/nav_work/nav/t18/frames_{tag}_live_v.npz')
    n = min(len(K), len(F['on'])); cy = np.unwrap(Z['cyaw'][:n]); t = Z['sim_t'][:n]
    rate = np.degrees(np.abs(np.gradient(cy, t)))
    B = [0, 10, 30, 60, 1e9]; C = {}
    prev = None
    for i in range(n):
        tr = K[i].get('tr') or []
        if K[i]['st'] in ('track', 'observe') and len(tr) >= 3 and not isinstance(tr[0], str):
            if prev is not None and tr[0] == prev[0] + 1:
                b = np.searchsorted(B, rate[i], 'right') - 1
                c = C.setdefault(('on' if F['on'][i] else 'wrong', b), [0, 0]); c[0] += 1; c[1] += tr[1] - prev[1]
            prev = tr
        else: prev = None
    tot = len(t); hist = np.histogram(rate, B)[0]
    print(tag, 'cam yaw-rate time share', ' '.join(f"{B[b]}-{B[b+1]:.0f}:{100*hist[b]/tot:.0f}%" for b in range(4)))
    for k in ('on', 'wrong'):
        print('   ', k, ' '.join(f"{B[b]}-{B[b+1]:.0f}deg/s: {100*C[(k,b)][1]/C[(k,b)][0]:.0f}% of {C[(k,b)][0]}" for b in range(4) if (k, b) in C))
