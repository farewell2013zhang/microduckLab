"""lat.py SEED: camera latency estimate. For many frame pairs (i, i-3) with a turn or travel, take the head/odometry pose
at wall - D for D in a range; floor warp agreement (mean clipped dE on textured floor pixels). Print mean per D."""
import sys, json, math, numpy as np, cv2
sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/g7')
from cam import cam_pose, pix_dir, project
seed = int(sys.argv[1])
CAM = f'/Users/samsung-pc/MicroduckLab/vision-sim/data/stepG_cam3/s{seed}'
R = [json.loads(l) for l in open(f'/Users/samsung-pc/MicroduckLab/nav_work/nav/g/gx3_s{seed}.jsonl') if l.startswith('{"d_odom')]
R = [r for r in R if 'head' in r]; wall = np.array([r['wall'] for r in R])
idx = [(int(n), float(w)) for n, w in (l.split() for l in open(f'{CAM}/index.txt'))]
def lab(im):
    L = cv2.cvtColor(cv2.blur(im, (3, 3)), cv2.COLOR_BGR2LAB).astype(np.float32); L[..., 0] *= 100 / 255; L[..., 1:] -= 128; return L
def pose(w):
    """odometry + head pose ('now' fields) interpolated between the log rows around wall time w"""
    k = int(np.clip(np.searchsorted(wall, w), 1, len(wall) - 1)); a, b = R[k - 1], R[k]
    f = float(np.clip((w - wall[k - 1]) / max(wall[k] - wall[k - 1], 1e-6), 0, 1))
    oa, ob = np.array(a['truth']), np.array(b['truth'])
    yaw = oa[2] + f * ((ob[2] - oa[2] + math.pi) % (2 * math.pi) - math.pi)
    qa, qb = np.array(a['head']['now_quat']), np.array(b['head']['now_quat'])
    if qa @ qb < 0: qb = -qb
    q = qa + f * (qb - qa); q /= np.linalg.norm(q)
    h = dict(a['head']); h['now_quat'] = list(q)
    h['now_grav'] = list(np.array(a['head']['now_grav']) * (1 - f) + np.array(b['head']['now_grav']) * f)
    h['now_h'] = a['head']['now_h'] * (1 - f) + b['head']['now_h'] * f
    h['tof_pos'] = list(np.array(a['head']['tof_pos']) * (1 - f) + np.array(b['head']['tof_pos']) * f)
    return cam_pose(h, oa[0] + f * (ob[0] - oa[0]), oa[1] + f * (ob[1] - oa[1]), yaw, now=True)
Ds = np.arange(0.0, 0.121, 0.01); acc = {D: [] for D in Ds}
for i in range(100, len(idx), 97):
    n, w = idx[i]; m, wj = idx[i - 3]
    Li, Lj = lab(cv2.imread(f'{CAM}/{n:05d}.jpg')), lab(cv2.imread(f'{CAM}/{m:05d}.jpg'))
    gm = sum(np.abs(cv2.Sobel(Li[..., c], cv2.CV_32F, 1, 0)) + np.abs(cv2.Sobel(Li[..., c], cv2.CV_32F, 0, 1)) for c in range(3))
    sv, su = np.where(gm > 30)
    if len(su) < 200: continue
    k_ = np.linspace(0, len(su) - 1, min(3000, len(su))).astype(int); su, sv = su[k_].astype(float), sv[k_].astype(float)
    for D in Ds:
        Ci, Ri = pose(w - D); Cj, Rj = pose(wj - D)
        ds = pix_dir(Ri, su, sv); dn = ds[:, 2] < -0.05
        P = Ci + ds[dn] * (Ci[2] / -ds[dn, 2])[:, None]
        uv, f_ = project(Cj, Rj, P); ok = f_ & (uv[:, 0] >= 0) & (uv[:, 0] <= 359) & (uv[:, 1] >= 0) & (uv[:, 1] <= 639)
        if ok.sum() < 100: acc[D].append(np.nan); continue
        c = Lj[uv[ok, 1].astype(int), uv[ok, 0].astype(int)]
        acc[D].append(float(np.mean(np.minimum(np.linalg.norm(Li[sv[dn][ok].astype(int), su[dn][ok].astype(int)] - c, axis=1), 40))))
A = np.array([acc[D] for D in Ds])
good = ~np.isnan(A).any(0)
print('pairs', good.sum())
for D, row in zip(Ds, A[:, good]):
    print(f'D {D:+.2f} s: mean {row.mean():.2f}  best for {np.sum(np.argmin(A[:, good], 0) == list(Ds).index(D))} pairs')
