"""nerr.py SLAM.json...: node error after a least-squares SE2 fit to truth (cm, mean/max), heading err (deg), and
loop edges off truth by > 25 cm or > 5 deg (count, list) - step G scoring (design 054 17.34)."""
import sys, json, math, numpy as np
wrap = lambda a: (a + math.pi) % (2 * math.pi) - math.pi
def rel(p, q):
    c, s = math.cos(p[2]), math.sin(p[2]); dx, dy = q[0] - p[0], q[1] - p[1]
    return np.array([c * dx + s * dy, -s * dx + c * dy, wrap(q[2] - p[2])])
def score(S):
    N = [n for n in S['nodes'] if n['truth']]
    P = np.array([n['pose'] for n in N]); T = np.array([n['truth'] for n in N])
    pc, tc = P[:, :2].mean(0), T[:, :2].mean(0); U, _, Vt = np.linalg.svd((P[:, :2] - pc).T @ (T[:, :2] - tc)); R = (U @ Vt).T
    if np.linalg.det(R) < 0: Vt[-1] *= -1; R = (U @ Vt).T
    th = math.atan2(R[1, 0], R[0, 0]); W = (P[:, :2] - pc) @ R.T + tc
    e = np.hypot(*(W - T[:, :2]).T) * 100; he = np.degrees(np.abs([wrap(a + th - b) for a, b in zip(P[:, 2], T[:, 2])]))
    Nall = S['nodes']; bad = []
    for x in S['edges']:
        if not x['loop'] or not Nall[x['a']]['truth'] or not Nall[x['b']]['truth']: continue
        r = rel(Nall[x['a']]['truth'], Nall[x['b']]['truth']); z = np.array(x['z'])
        dp, dt = math.hypot(*(r[:2] - z[:2])), math.degrees(abs(wrap(r[2] - z[2])))
        if dp > 0.25 or dt > 5: bad.append((x['a'], x['b'], round(dp, 2), round(dt, 1), x.get('cam', False)))
    nl = sum(x['loop'] for x in S['edges']); nc = sum(bool(x.get('cam')) for x in S['edges'])
    return f"nodes {len(Nall)} err mean {e.mean():.1f} max {e.max():.1f} cm, head mean {he.mean():.1f} max {he.max():.1f} deg | loops {nl} (cam {nc}), off-truth {len(bad)} {bad[:8]}"
for f in sys.argv[1:]:
    print(f.split('/')[-1], score(json.load(open(f))))
