"""t7i/rng_i.py TAG MODE: range check on measured visible on-target frames (truth; calibration clip only):
range from blob bottom (bb y1) and from the TRUE projected bbox bottom (Z y1), both with the robot's pose, vs true range."""
import sys, json, numpy as np
sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/t7'); sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/g7')
from load import load, robotd_at, RUNS
from cam import cam_pose, pix_dir
tag, mode = sys.argv[1:3]
D = load(tag); F = D['F']; sy = json.load(open(f'{RUNS}/{tag}.sync.json')); S = robotd_at(D['R'], F['stamp_mono'] + sy['head_lag_ms'] * 1e6)
Z = np.load(f'{RUNS}/{tag}.truth.npz'); z = np.load(f'frames_{tag}_{mode}.npz'); K = [json.loads(l) for l in open(f'{RUNS}/{tag}.trk_{mode}.jsonl')]
T = D['T']; t = Z['sim_t']; tx = np.interp(t, T['st'], T['trunk'][:, 0]); ty = np.interp(t, T['st'], T['trunk'][:, 1]); tw = np.interp(t, T['st'], T['yaw'])
print([k for k in Z.keys()])
def rr(C, Rwc, u, v):
    d = pix_dir(Rwc, np.array([u]), np.array([v]))[0]; hz = np.hypot(d[0], d[1])
    return C[2] * hz / -d[2] if d[2] < -1e-3 else np.nan
A = []
for i, k in enumerate(K):
    if not (z['on'][i] and z['vis'][i] and k['net'] and k['misses'] == 0 and k['bb'] and k['bb'][3] < 637): continue
    hd = {'now_quat': S['tq'][i], 'now_grav': S['grav'][i], 'now_h': float(S['th'][i]), 'tof_pos': S['tpos'][i]}
    C, Rwc = cam_pose(hd, tx[i], ty[i], tw[i], now=True)
    tr = np.hypot(Z['mx'][i] - C[0], Z['my'][i] - C[1])
    A.append((tr, rr(C, Rwc, k['u'], k['bb'][3] + .5), rr(C, Rwc, Z['cu'][i], Z['y1'][i]) if np.isfinite(Z['y1'][i]) and Z['y1'][i] < 637 else np.nan, k['bb'][3], Z['y1'][i], C[2]))
A = np.array(A); print(len(A), 'cam h p50', np.median(A[:, 5]))
for lo, hi in ((0, 1), (1, 2), (2, 4), (4, 99)):
    m = (A[:, 0] >= lo) & (A[:, 0] < hi)
    if m.any(): print(f'true {lo}-{hi} m n{m.sum()}: blob/true p10/50/90', np.nanpercentile(A[m, 1] / A[m, 0], [10, 50, 90]).round(2), ' truthbox/true', np.nanpercentile(A[m, 2] / A[m, 0], [10, 50, 90]).round(2), 'rows blob-truth p50', np.nanmedian(A[m, 3] - A[m, 4]))
