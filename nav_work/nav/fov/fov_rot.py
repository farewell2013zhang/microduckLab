"""fov_rot.py SEED: horizontal focal length of the twin head camera from in-place rotations (no scene geometry needed).
Frames of stepG_cam4/sSEED paired by render sim time with g/gx4_sSEED.jsonl (con2.py prelude, truth pose + logged head).
Pairs of frames (gap <= 0.6 s) where the camera position moves < 1.5 cm but the camera yaw (world, from truth trunk yaw
+ head quat) changes 3-12 deg. Image shift along the upright x axis (columns) and y axis (rows) by phase correlation of
the central band. For a rotation about the vertical axis the column shift at the centre is F_h * tan(dyaw).
Writes fov_rot_sSEED.npz rows (dyaw deg, dpitch deg, du px, dv px, response)."""
import sys, os, math, numpy as np, cv2
os.environ['GDATA'] = '4'; os.environ['POSE'] = 'truth'
src = open('/Users/samsung-pc/MicroduckLab/nav_work/nav/g7/con2.py').read().split('\nrows = []')[0]
src = src.replace("seed = int(sys.argv[1]); draw = [int(x) for x in sys.argv[2:]]", "seed = sys.argv[1]; draw = []")
exec(src)
OUT = '/Users/samsung-pc/MicroduckLab/nav_work/nav/fov'
def yaw_pitch(Rw):
    f = Rw[:, 0]  # camera forward in the world
    return math.degrees(math.atan2(f[1], f[0])), math.degrees(math.asin(np.clip(f[2], -1, 1)))
P = [pose(w, 'truth') for n, w in fr]
YP = np.array([yaw_pitch(r) for c, r in P]); C = np.array([c for c, r in P])
rows = []; cache = {}
def gray(n):
    if n not in cache:
        im = cv2.imread(f'{CAM}/{n:05d}.jpg', cv2.IMREAD_GRAYSCALE)
        cache[n] = None if im is None else im[160:480].astype(np.float32)   # central band of rows
        if len(cache) > 50: cache.pop(next(iter(cache)))
    return cache[n]
H = cv2.createHanningWindow((360, 320), cv2.CV_32F)
for i in range(len(fr)):
    for j in range(i + 1, min(i + 6, len(fr))):
        if fr[j][1] - fr[i][1] > 0.6: break
        dy = (YP[j, 0] - YP[i, 0] + 180) % 360 - 180; dp = YP[j, 1] - YP[i, 1]
        if np.hypot(*(C[j, :2] - C[i, :2])) > 0.015 or not 3 <= abs(dy) <= 12: continue
        a, b = gray(fr[i][0]), gray(fr[j][0])
        if a is None or b is None: continue
        (du, dv), resp = cv2.phaseCorrelate(a, b, H)
        rows.append((dy, dp, du, dv, resp, fr[i][0], fr[j][0]))
R_ = np.array(rows)
np.savez(f'{OUT}/fov_rot_s{seed}.npz', R=R_)
print(len(R_), 'pairs')
g = R_[R_[:, 4] > 0.1]
t = np.tan(np.radians(g[:, 0]))
# robust slope through 0: du = k * tan(dyaw)
k = np.median(g[:, 2] / t)
for it in range(3):
    res = g[:, 2] - k * t; ok = np.abs(res) < 3 * 1.4826 * np.median(np.abs(res)) + 1
    k = float((g[ok, 2] * t[ok]).sum() / (t[ok] ** 2).sum())
print(f'kept {ok.sum()} of {len(g)}; column shift / tan(dyaw) = {k:.1f} px  (sign: + = image moves right when yaw grows)')
print(f'F_h = {abs(k):.1f} px -> horizontal FOV over 360 px = {2 * math.degrees(math.atan(180 / abs(k))):.1f} deg')
print(f'row shift: median |dv| {np.median(np.abs(g[:, 3])):.2f} px vs median |du| {np.median(np.abs(g[:, 2])):.1f} px')
print('candidate F: 434.6 (45 deg on 360 side), 773 (26.2 deg, HALF 13.1), 543 (37 deg)')
