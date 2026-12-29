"""t13d/trustfeat13d.py SUF: features at the frame an epi-trusted lock became trusted, right vs wrong (target visible)."""
import sys, json, numpy as np
O = '/Users/samsung-pc/MicroduckLab/nav_work/nav/t13d'; R9 = '/Users/samsung-pc/MicroduckLab/nav_work/nav/t9/runs'
TAGS = [f'{a}_l_s{s}' for a in ('t9b', 't9f1', 't9f2', 't9f12') for s in (37, 39, 42)]
F = {'right': [], 'wrong': []}
for tag in TAGS:
    Z = np.load(f'{O}/frames_{tag}_rp_{sys.argv[1]}_v.npz'); on, vis = Z['on'], Z['vis']; n = len(on)
    K = [json.loads(l) for l in open(f'{O}/out/{tag}.trk_rp_{sys.argv[1]}.jsonl')][:n]
    T = np.load(f'{R9}/{tag}.truth.npz')
    for i in range(1, n):
        t, tp = K[i].get('tr'), K[i - 1].get('tr')
        if K[i]['st'] == 'track' and t and len(t) >= 3 and t[2] == 1 and t[1] >= 1 and not (tp and len(tp) >= 3 and tp[2] == 1 and K[i-1]['path'] == K[i]['path'] and K[i-1]['st'] == 'track') and vis[i]:
            k = K[i]; ep = k.get('ep') or [None, None, 0, 0]; bb = k['bb'] or [0, 0, 0, 0]
            j = i; 
            while j > 0 and K[j-1]['st'] == 'track' and K[j-1]['path'] == k['path']: j -= 1
            # distance of lock bbox to truth bbox (px gap)
            gx = max(0, T['x0'][i] - bb[2], bb[0] - T['x1'][i]); gy = max(0, T['y0'][i] - bb[3], bb[1] - T['y1'][i])
            F['right' if on[i] else 'wrong'].append(dict(e=ep[0], eo=ep[1], nob=ep[2], nom=ep[3], age=i - j, path=k['path'][:3], area=(bb[2]-bb[0])*(bb[3]-bb[1]),
                 bot=bb[3], tgt_area=float((T['x1'][i]-T['x0'][i])*(T['y1'][i]-T['y0'][i])), gap=float(np.hypot(gx, gy)), dist=float(T['dist'][i])))
for k, L in F.items():
    a = lambda f: np.array([x[f] if x[f] is not None else np.nan for x in L], float)
    print(k, len(L), 'e med', np.nanmedian(a('e')).round(1), 'eo med', np.nanmedian(a('eo')).round(1), 'nob med', np.median(a('nob')), 'age med', np.median(a('age')),
          'paths', {p: sum(x['path'] == p for x in L) for p in ('net', 'mem', 'coa', 'swi')}, 'tgt_area med', np.median(a('tgt_area')).round(0), 'gap<30px', int((a('gap') < 30).sum()), 'dist med', np.median(a('dist')).round(2))
json.dump(F, open(f'out/trustfeat_{sys.argv[1]}.json', 'w'))
for x in F['wrong']: print({k: (round(v, 2) if isinstance(v, float) else v) for k, v in x.items()})
