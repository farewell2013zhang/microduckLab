import sys, json, math, numpy as np, cv2, time
sys.argv = ['x']
import camfit as C
O = np.load('kf_s9_shadowfit_head.npy')
CAM = '/Users/samsung-pc/MicroduckLab/vision-sim/data/stepG_cam/s9'
def edges(im):
    g = cv2.cvtColor(im.astype(np.uint8), cv2.COLOR_BGR2LAB)
    e = np.zeros(g.shape[:2], bool)
    for ch in range(3): e |= cv2.Canny(g[..., ch], 20, 50) > 0
    return e
def cost_fn(n, t):
    big = cv2.resize(cv2.imread(f'{CAM}/{n:05d}.jpg'), (90, 160), interpolation=cv2.INTER_AREA)
    E = edges(big); DT = cv2.distanceTransform((~E).astype(np.uint8), cv2.DIST_L2, 3)
    def f(p):
        e = edges(C.render(t, p))
        if e.sum() < 20: return 99.0
        return float(np.mean(np.minimum(DT[e], 8)))
    return f
for r in O[[1, 5, 9, 3]]:
    n, t = int(r[0]), list(r[2:5]); f = cost_fn(n, t); t0 = time.time()
    best = None
    for p0 in ([0, 0, 0, 0.13, 0.36, 0], [0, 0, 0, 0.13, 0.2, 0]):
        b = C.minimize(f, p0, options={'maxfev': 400})
        if best is None or b.fun < best.fun: best = b
    C.render(t, best.x); pos, R = C.camstate(); C.render(t, r[5:11]); pos0, R0 = C.camstate()
    v, v0 = -R[:, 2], -R0[:, 2]
    print(n, f'chamfer: h {pos[2]:.3f} down {math.degrees(math.asin(-v[2])):.1f} yaw {math.degrees(math.atan2(v[1], v[0])):.1f} cost {best.fun:.2f} | shadow fit: h {pos0[2]:.3f} down {math.degrees(math.asin(-v0[2])):.1f} yaw {math.degrees(math.atan2(v0[1], v0[0])):.1f} err {r[11]:.1f} | pos diff {np.linalg.norm(pos[:2]-pos0[:2]):.3f} {time.time()-t0:.0f}s', flush=True)
