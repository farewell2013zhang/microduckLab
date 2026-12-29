"""t13d/trustby13d.py SUF: how trusted locks got trust (appearance at mem relock: ns=0, or epi: ns>=1), right/wrong at the trust frame."""
import sys, json, numpy as np
O = '/Users/samsung-pc/MicroduckLab/nav_work/nav/t13d'
TAGS = [f'{a}_l_s{s}' for a in ('t9b', 't9f1', 't9f2', 't9f12') for s in (37, 39, 42)]
C = {}
for tag in TAGS:
    Z = np.load(f'{O}/frames_{tag}_rp_{sys.argv[1]}_v.npz'); on, vis = Z['on'], Z['vis']; n = len(on)
    K = [json.loads(l) for l in open(f'{O}/out/{tag}.trk_rp_{sys.argv[1]}.jsonl')][:n]
    for i in range(1, n):
        t, tp = K[i].get('tr'), K[i - 1].get('tr')
        if K[i]['st'] == 'track' and t and len(t) >= 3 and t[2] == 1 and not (tp and len(tp) >= 3 and tp[2] == 1 and K[i-1]['path'] == K[i]['path'] and K[i-1]['st'] == 'track'):
            j = i
            while j < n and K[j]['st'] == 'track' and K[j]['path'] == K[i]['path']: j += 1
            how = 'app' if t[1] == 0 else 'epi'; res = 'unk' if not vis[i] else ('right' if on[i] else 'wrong')
            k = (how, res); c = C.setdefault(k, [0, 0]); c[0] += 1; c[1] += int((vis & ~on)[i:j].sum())
for k in sorted(C): print(k, 'locks', C[k][0], 'later vw frames', C[k][1])
