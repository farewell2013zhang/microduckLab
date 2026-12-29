"""t43/diag43d.py (sensor pose; EMO_LOCAL 0 / 1 / 2 via emo43b):  T43b diagnosis - recompute the colour-edge evidence on sampled slow tracked frames (turn < 30 deg/s, twin NEW 12)
with the SENSOR pose (as online) and with the TRUE camera pose; verdict counts per class (right / wrong). Answers: is the false 'move'
on wrong locks caused by pose error? Lock mask = lock box (as draw43). Prints a table only."""
import os, sys, json, random, numpy as np, cv2
N = '/Users/samsung-pc/MicroduckLab/nav_work/nav'; sys.path.insert(0, f'{N}/t43'); sys.path.insert(0, f'{N}/t36')
import emo43b as emo43, ana43 as A, gate43 as G
from collections import Counter
K = np.array([[434.55844123, 0, 179.5], [0, 434.55844123, 319.5], [0, 0, 1]])
P = dict(G.P_DEF); P.update(MF=0.2, NMIN=3, LAGREE=1, NBG=20)
random.seed(1); NS = int(sys.argv[1]) if len(sys.argv) > 1 else 120
S = {'right': [], 'wrong': []}
for t in A.tags('new'):
    z = np.load(f'{N}/t28/sc/frames_{t}_rp_c3c_v38.npz'); on, trk = z['on'].astype(bool), z['trk'].astype(bool)
    rows = [json.loads(l) for l in open(f'{N}/t28/out/{t}.trk_rp_c3c.jsonl')]
    for l in open(f'{N}/t43/out/{t}.emo_log.jsonl'):
        q = json.loads(l); i = q['i']
        if q.get('ev') is None or q['w'] is None or q['w'] >= 30 or i >= len(on) or not trk[i] or i < 17 or not rows[i].get('bb'): continue
        v, _ = G.verdict(dict(ev=q['ev'], fd=q.get('fd')), P)
        S['right' if on[i] else 'wrong'].append((t, i, rows[i]['bb'], v))
res = Counter()
for cls in S:
    for t, i, b, vlog in random.sample(S[cls], min(NS, len(S[cls]))):
        r = np.load(f'{N}/t19/res/rs_{t}.npz'); st = np.load(f'{N}/t19/truth/{t}.truth19.npz')['sim_t']
        msk = np.zeros((640, 360), bool); msk[b[1]:b[3] + 1, b[0]:b[2] + 1] = True
        for src in ('0', '1', '2'):
            os.environ['EMO_LOCAL'] = src; R, C = r['Rr_cv'], r['Cr']
            E = emo43.EdgeMotion(K)
            for j in range(i - 16, i + 1):
                rgb = cv2.cvtColor(cv2.imread(f'{N}/t9/runs/{t}_frames/{j:06d}.jpg'), cv2.COLOR_BGR2RGB)
                E.push(rgb, st[j], False, R[j].T @ R[j - 1], R[j].T @ (C[j - 1] - C[j]))
                if j < i: E.commit()
            ev = E.evidence(msk, 0.5); v, _ = G.verdict(dict(ev=ev, fd=None), P)
            res[(cls, src, v or 'ct')] += 1
            if src == '0': res[(cls, 'log', vlog or 'ct')] += 1
print('class pose | move still cannot-tell (n)')
for cls in S:
    for src in ('log', '0', '1', '2'):
        n = sum(res[(cls, src, v)] for v in ('move', 'still', 'ct'))
        print(f'{cls:5s} {src:6s} | ' + ' '.join(f'{100 * res[(cls, src, v)] / max(n, 1):5.0f}%' for v in ('move', 'still', 'ct')) + f'  ({n})')
