"""calib2.py SEED: camera model check by floor-warp residual flow (truth poses, latency LAT): for each parameter set,
warp j onto i through the floor, Farneback flow, subtract the median flow (global rotation), median |rest| on textured
lower-half pixels. Parameters: focal scale FS, height offset DH, lateral offset DL (camera left of the ToF, m), fwd DF."""
import os, sys, math, itertools, numpy as np, cv2
os.environ['POSE'] = 'truth'
sys.argv = ['con1.py', '8']
src = open('con1.py').read(); exec(src[:src.index('rows = []')])
import cam
pairs = []
for i in range(60, len(fr), 300):
    n, w, r = fr[i]
    for jj in range(i - 1, max(-1, i - 10), -1):
        if w - fr[jj][1] > 0.5 and w - fr[jj][1] < 1.0:
            pairs.append((i, jj)); break
print('pairs', len(pairs))
imgs = {}
def L_(k):
    if k not in imgs: imgs[k] = lab(cv2.imread(f'{CAM}/{fr[k][0]:05d}.jpg'))
    return imgs[k]
def cost(FS, DH, DL, DF):
    F0 = cam.F; cam.F = F0 * FS; out = []
    for i, j in pairs:
        Ci, Ri = pose(fr[i][1] - LAT); Cj, Rj = pose(fr[j][1] - LAT)
        off = np.array([DF, DL, DH])
        Ci = Ci + Ri @ off; Cj = Cj + Rj @ off
        Li, Lj = L_(i), L_(j)
        d = cam.pix_dir(Ri, uu.ravel(), vv.ravel()); down = d[:, 2] < -1e-3
        t = np.where(down, Ci[2] / np.maximum(-d[:, 2], 1e-6), np.nan); P = Ci + d * t[:, None]
        uv, front = cam.project(Cj, Rj, np.nan_to_num(P))
        mx = np.where(down & front, uv[:, 0], -1).reshape(640, 360).astype(np.float32); my = np.where(down & front, uv[:, 1], -1).reshape(640, 360).astype(np.float32)
        W = cv2.remap(Lj, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(-999, 0, 0))
        valid = (mx >= 0) & (mx <= 359) & (my >= 0) & (my <= 639) & down.reshape(640, 360)
        gi = np.clip(Li[..., 0] * 2.55, 0, 255).astype(np.uint8); gw = np.clip(np.where(valid, W[..., 0], Li[..., 0]) * 2.55, 0, 255).astype(np.uint8)
        fl = cv2.calcOpticalFlowFarneback(gw, gi, None, 0.5, 3, 21, 3, 5, 1.1, 0)
        gm = np.abs(cv2.Sobel(gi, cv2.CV_32F, 1, 0)) + np.abs(cv2.Sobel(gi, cv2.CV_32F, 0, 1))
        m = valid & (gm > 40); m[:400, :] = False   # bottom rows only: floor close to the robot
        if m.sum() < 300: continue
        fx, fy = fl[..., 0][m], fl[..., 1][m]
        out.append(float(np.median(np.hypot(fx - np.median(fx), fy - np.median(fy)))))
    cam.F = F0
    return np.mean(out), len(out)
print('base', cost(1, 0, 0, 0))
res = []
for FS, DH, DL in itertools.product((0.9, 1.0, 1.1), (-0.04, -0.02, 0, 0.02, 0.04), (0, 0.022, -0.022)):
    c, n = cost(FS, DH, DL, 0); res.append((c, FS, DH, DL)); 
res.sort()
for r in res[:8]: print('cost %.2f FS %.2f DH %+.3f DL %+.3f' % r)
print('worst', res[-1])
