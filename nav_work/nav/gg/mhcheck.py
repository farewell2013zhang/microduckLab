"""mhcheck.py SLAM.json...: for each accepted Manhattan heading measurement, its offset vs the node's TRUE heading error
at creation time (online pose, house frame fitted to truth) - right when they agree within 5 deg (17.34)."""
import sys, json, math, glob, numpy as np
wrap = lambda a: (a + math.pi) % (2 * math.pi) - math.pi
tot = dict(ok=0, bad=0); bigbad = []
for f in sys.argv[1:]:
    S = json.load(open(f)); N = S['nodes']
    if not S.get('mh'): continue
    K = [k for k, n in enumerate(N) if n['truth'] and n.get('online')]
    P = np.array([N[k]['pose'] for k in K]); T = np.array([N[k]['truth'] for k in K])
    pc, tc = P[:, :2].mean(0), T[:, :2].mean(0); U, _, Vt = np.linalg.svd((P[:, :2] - pc).T @ (T[:, :2] - tc)); R = (U @ Vt).T
    th = math.atan2(R[1, 0], R[0, 0])
    for m in S['mh']:
        if not m['ok'] or m['off_deg'] is None or m['node'] == 0: continue
        n = N[m['node']]
        if not n['truth'] or not n.get('online'): continue
        terr = math.degrees(wrap(n['online'][2] + th - n['truth'][2]))
        d = abs(m['off_deg'] - terr)
        k = 'ok' if d < 5 else 'bad'; tot[k] += 1
        if k == 'bad': bigbad.append((f.split('/')[-1][:22], m['node'], round(m['off_deg'], 1), round(terr, 1)))
print(tot); print('wrong by > 5 deg (run, node, measured off, true err):'); [print(' ', b) for b in bigbad]
