"""t13d/trustan13d.py SUF [ODIR]: locks that became trusted: right / wrong at the trust frame, their later visible-wrong frames."""
import sys, json, numpy as np
O = sys.argv[2] if len(sys.argv) > 2 else '/Users/samsung-pc/MicroduckLab/nav_work/nav/t13a'
TAGS = [f'{a}_l_s{s}' for a in ('t9b', 't9f1', 't9f2', 't9f12') for s in (37, 39, 42)]
A = dict(right=0, wrong=0, unk=0, vw_wrong=0, on_right=0, vw_tot=0, wrong_forced=0, right_forced=0); W = []
for tag in TAGS:
    Z = np.load(f'{O}/frames_{tag}_rp_{sys.argv[1]}_v.npz'); on, vis = Z['on'], Z['vis']; n = len(on)
    K = [json.loads(l) for l in open(f'{O}/out/{tag}.trk_rp_{sys.argv[1]}.jsonl')][:n]
    A['vw_tot'] += int((vis & ~on & Z['trk']).sum())
    for i in range(1, n):
        t, tp = K[i].get('tr'), K[i - 1].get('tr')
        if K[i]['st'] == 'track' and t and len(t) >= 3 and t[2] == 1 and not (tp and len(tp) >= 3 and tp[2] == 1 and K[i-1]['path'] == K[i]['path'] and K[i-1]['st'] == 'track'):
            j = i
            while j < n and K[j]['st'] == 'track' and K[j]['path'] == K[i]['path']: j += 1
            fc = K[i]['path'].startswith('mem@')
            if not vis[i]: A['unk'] += 1
            elif on[i]: A['right'] += 1; A['on_right'] += int(on[i:j].sum()); A['right_forced'] += fc
            else:
                A['wrong'] += 1; v = int((vis & ~on)[i:j].sum()); A['vw_wrong'] += v; A['wrong_forced'] += fc; W.append((tag, i, v, K[i]['path']))
print(A); W.sort(key=lambda w: -w[2]); print('top wrong trusted', W[:8])
