"""calib.py SEED: self-calibration of the camera model on floor warps (truth poses interpolated, latency 0.05 s):
grid over focal scale FS, height offset DH, pitch offset DP (deg, about the camera's left axis), lateral offset DY."""
import sys, json, math, numpy as np, cv2, itertools
sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/g7')
import cam
exec(open('lat_t.py').read().split('Ds = np.arange')[0])
pairs = []
for i in range(100, len(idx), 97):
    n, w = idx[i]; m, wj = idx[i - 3]
    Li, Lj = lab(cv2.imread(f'{CAM}/{n:05d}.jpg')), lab(cv2.imread(f'{CAM}/{m:05d}.jpg'))
    gm = sum(np.abs(cv2.Sobel(Li[..., c], cv2.CV_32F, 1, 0)) + np.abs(cv2.Sobel(Li[..., c], cv2.CV_32F, 0, 1)) for c in range(3))
    sv, su = np.where(gm > 30)
    if len(su) < 200: continue
    k_ = np.linspace(0, len(su) - 1, min(1500, len(su))).astype(int)
    pairs.append((Li, Lj, su[k_].astype(float), sv[k_].astype(float), pose(w - 0.05), pose(wj - 0.05)))
def rp(dp):
    c, s = math.cos(math.radians(dp)), math.sin(math.radians(dp))
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])  # about camera y (left): + = nose down
def total(FS, DH, DP):
    F0 = cam.F; cam.F = F0 * FS
    tot = []
    for Li, Lj, su, sv, (Ci, Ri), (Cj, Rj) in pairs:
        Ci2 = Ci + [0, 0, DH]; Cj2 = Cj + [0, 0, DH]; Ri2 = Ri @ rp(DP); Rj2 = Rj @ rp(DP)
        ds = cam.pix_dir(Ri2, su, sv); dn = ds[:, 2] < -0.05
        P = Ci2 + ds[dn] * (Ci2[2] / -ds[dn, 2])[:, None]
        uv, f_ = cam.project(Cj2, Rj2, P); ok = f_ & (uv[:, 0] >= 0) & (uv[:, 0] <= 359) & (uv[:, 1] >= 0) & (uv[:, 1] <= 639)
        if ok.sum() < 50: continue
        c = Lj[uv[ok, 1].astype(int), uv[ok, 0].astype(int)]
        tot.append(float(np.mean(np.minimum(np.linalg.norm(Li[sv[dn][ok].astype(int), su[dn][ok].astype(int)] - c, axis=1), 40))))
    cam.F = F0
    return np.mean(tot)
print('pairs', len(pairs), 'base', round(total(1, 0, 0), 2))
res = []
for FS, DH, DP in itertools.product((0.9, 0.95, 1.0, 1.05, 1.1), (-0.03, -0.015, 0, 0.015, 0.03), (-3, -1.5, 0, 1.5, 3)):
    res.append((total(FS, DH, DP), FS, DH, DP))
res.sort()
for r in res[:8]: print('cost %.2f FS %.2f DH %+.3f DP %+.1f' % r)
