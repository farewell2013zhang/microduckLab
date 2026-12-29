import sys, json, math, numpy as np, cv2
sys.argv = ['x']
import camfit as C
O = np.load('kf_s9_shadowfit_head.npy')
CAM = '/Users/samsung-pc/MicroduckLab/vision-sim/data/stepG_cam/s9'
for r in O[[1, 5, 9]]:
    n, t = int(r[0]), list(r[2:5])
    img = cv2.GaussianBlur(cv2.resize(cv2.imread(f'{CAM}/{n:05d}.jpg'), (90, 160), interpolation=cv2.INTER_AREA).astype(np.float32), (5, 5), 0)
    f = lambda p: float(np.mean(abs(cv2.GaussianBlur(C.render(t, p), (5, 5), 0) - img)))
    b = C.minimize(f, [0, 0, 0, 0.13, 0.36, 0], options={'maxfev': 400})
    C.render(t, b.x); pos, R = C.camstate(); C.render(t, r[5:11]); pos0, R0 = C.camstate()
    v, v0 = -R[:, 2], -R0[:, 2]
    print(n, f'fast: h {pos[2]:.3f} down {math.degrees(math.asin(-v[2])):.1f} yaw {math.degrees(math.atan2(v[1], v[0])):.1f} err {b.fun:.1f} | shadows: h {pos0[2]:.3f} down {math.degrees(math.asin(-v0[2])):.1f} yaw {math.degrees(math.atan2(v0[1], v0[0])):.1f} err {r[11]:.1f}  pos diff {np.linalg.norm(pos[:2]-pos0[:2]):.3f}')
