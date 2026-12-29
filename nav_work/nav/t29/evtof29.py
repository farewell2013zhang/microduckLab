"""t29/evtof29.py TAG: check of the ToF still/changed score against the truth mover (diagnostic only): hit cells far from the mover
(> 0.6 m) vs on the moving mover (< 0.25 m, speed > 0.1)."""
import sys, json, math, numpy as np, tof29 as T
tag = sys.argv[1]; ANG = float(sys.argv[2]) if len(sys.argv) > 2 else 2.8
T.COS_HALF = math.cos(math.radians(ANG))
Tf = T.rec(tag)
rows = [json.loads(l) for l in open(f'{T.RUNS}/{tag}.jsonl') if '"tofz"' in l]
mv = []; sp = []
prev = None
for r in rows:
    m = (r.get('follow') or {}).get('mover_w'); o = r['odom']; t = r['truth']
    if m is None: mv.append(None); continue
    # mover truth world -> odom frame via this row's (truth, odom) robot poses
    dx, dy = m[0] - t[0], m[1] - t[1]; a = o[2] - t[2]; c, s = math.cos(a), math.sin(a)
    mv.append((o[0] + c * dx - s * dy, o[1] + s * dx + c * dy, r['sim_t'], m))
res = {'far': [0, 0, 0], 'on': [0, 0, 0]}
for k in range(12, len(rows), 3):
    if mv[k] is None: continue
    j0 = max(0, k - 10); spd = None
    if mv[j0] is not None and mv[k][2] > mv[j0][2]: spd = math.hypot(mv[k][3][0] - mv[j0][3][0], mv[k][3][1] - mv[j0][3][1]) / (mv[k][2] - mv[j0][2])
    for j in np.where(Tf['cls'][k] == 2)[0]:
        p = Tf['P'][k, j]; d = math.hypot(p[0] - mv[k][0], p[1] - mv[k][1])
        key = 'far' if d > 0.6 else ('on' if (d < 0.25 and spd is not None and spd > 0.1) else None)
        if key is None: continue
        a, b = T.still_score(Tf, k, j)
        res[key][0] += 1; res[key][1] += int(b > 0); res[key][2] += int(a > 0 and b == 0)
for k, (n, nm, ns) in res.items(): print(tag, ANG, k, 'hits', n, 'changed %.3f' % (nm / max(n, 1)), 'still %.3f' % (ns / max(n, 1)), 'unknown %.3f' % (1 - (nm + ns) / max(n, 1)))
