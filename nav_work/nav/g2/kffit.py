# kffit.py SEED: keyframes as in placerec.py (nodes every 2 m of true travel, new keyframe per 30 deg), then fit the
# camera pose of each keyframe by render matching (camfit). Saves kf_sSEED.npz: frame, node, truth, fit params,
# camera position (3) and rotation (3x3, columns cam right/up/back) in the world.
import sys, json, math, numpy as np, cv2
seed = int(sys.argv[1]); sys.argv = sys.argv[:1]
import camfit as C
def edges(im):
    g = cv2.cvtColor(im.astype(np.uint8), cv2.COLOR_BGR2LAB); e = np.zeros(g.shape[:2], bool)
    for ch in range(3): e |= cv2.Canny(g[..., ch], 20, 50) > 0
    return e
def cost_fn(n, t):
    E = edges(cv2.resize(cv2.imread(f'{CAM}/{n}.jpg'), (90, 160), interpolation=cv2.INTER_AREA))
    DT = cv2.distanceTransform((~E).astype(np.uint8), cv2.DIST_L2, 3)
    def f(p):
        e = edges(C.render(t, p))
        return 99.0 if e.sum() < 20 else float(np.mean(np.minimum(DT[e], 8)))
    return f
CAM = f'/Users/samsung-pc/MicroduckLab/vision-sim/data/stepG_cam/s{seed}'
Rr = [json.loads(l) for l in open(f'{C.NAV}/mc_s{seed}_L1.jsonl') if l.startswith('{"d_odom')]
wall = np.array([r['wall'] for r in Rr]); fr = []
for n, w in (l.split() for l in open(f'{CAM}/index.txt')):
    k = int(np.argmin(abs(wall - float(w))))
    if abs(wall[k] - float(w)) < 0.2: fr.append((n, Rr[k]['truth']))
nodes, travel, last, cur = [], 0.0, None, None
for n, t in fr:
    if last is not None: travel += math.hypot(t[0] - last[0], t[1] - last[1])
    last = t
    if cur is None or travel >= 2.0 * len(nodes): cur = []; nodes.append(cur)
    if all(abs((t[2] - k[1][2] + math.pi) % (2 * math.pi) - math.pi) >= math.radians(30) for k in cur): cur.append((n, t))
import os
rows = list(np.load(f'kf_s{seed}.npy')) if os.path.exists(f'kf_s{seed}.npy') else []
done = {int(r[0]) for r in rows}
for ni, kf in enumerate(nodes):
    for n, t in kf:
        if int(n) in done: continue
        f = cost_fn(n, t)  # edge chamfer: render edges -> distance to the stored frame's edges (shadows/reflections ignored)
        best = None
        for p0 in ([0, 0, 0, 0.13, 0.36, 0], [0, 0, 0, 0.13, 0.2, 0]):
            r = C.minimize(f, p0, options={'maxfev': 400})
            if best is None or r.fun < best.fun: best = r
        C.render(t, best.x); pos, R = C.camstate()
        rows.append(np.concatenate([[int(n), ni], t[:3], best.x, [best.fun], pos, R.ravel()]))
        np.save(f'kf_s{seed}.npy', np.array(rows))
        print(f'node {ni} frame {n} cost {best.fun:.2f} h {pos[2]:.3f} dyaw {math.degrees(best.x[2]):+.1f}', flush=True)
np.save(f'kf_s{seed}.npy', np.array(rows))
