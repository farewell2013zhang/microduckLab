"""t7/netcheck2.py TAG [N]: design 055 T7 follow-up test 3 - the motion net Bb on twin frames, box moving (>= 400 box px):
  robotd:  camera step from robotd at the render stamp (as trk.py 'aligned');
  truth:   camera step from the simulator's true trunk pose (position + IMU quaternion, interpolated at the render sim
           time) with the robotd head-in-trunk attitude (0.1-0.5 deg from the true joint);
  still:   frames whose camera turned < 3 deg/s and moved < 5 mm over the step, box speed >= 0.3 m/s (truth step).
Recall = share of box pixels called moving; flagged = > 2 % of them; draws frame | net mask for a few."""
import sys, json, numpy as np, cv2
sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/t7'); sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/g7'); sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/vision-sim')
from load import load, robotd_at, RUNS
from cam import cam_pose, qmat, F as FPX, CX, CY, CAM_DL, CAM_DH
from truth import box_mask
import torch; torch.set_num_threads(1)
from motion_net import Runner
tag = sys.argv[1]; N = int(sys.argv[2]) if len(sys.argv) > 2 else 200
D = load(tag); R, F, T = D['R'], D['F'], D['T']; sy = json.load(open(f'{RUNS}/{tag}.sync.json'))
Z = np.load(f'{RUNS}/{tag}.truth.npz')
S = robotd_at(R, F['stamp_mono'] + sy['head_lag_ms'] * 1e6)
K = np.array([[FPX, 0, CX], [0, FPX, CY], [0, 0, 1.0]]); P = np.array([[0, 0, 1.0], [-1, 0, 0], [0, -1, 0]])
st = T['st']; q = T['quat'].copy()
for i in range(1, len(q)):
    if q[i] @ q[i - 1] < 0: q[i] = -q[i]
def li(a, t): return np.array([np.interp(t, st, a[:, j]) for j in range(a.shape[1])])
def pose_robotd(i):
    hd = {'now_quat': S['tq'][i], 'now_grav': S['grav'][i], 'now_h': float(S['th'][i]), 'tof_pos': S['tpos'][i]}
    C, Rwc = cam_pose(hd, *S['odom'][i], now=True); return Rwc @ P, C
def pose_truth(i):
    t = F['sim_t'][i]; qq = li(q, t); qq /= np.linalg.norm(qq); p = li(T['trunk'], t)
    Rt = qmat(qq); Rwc = Rt @ qmat(S['tq'][i]); C = p + Rt @ S['tpos'][i]
    C = C + Rwc @ np.array([0.0, CAM_DL, 0.0]) + np.array([0.0, 0.0, CAM_DH]); return Rwc @ P, C
net = Runner('Bb'); rng = np.random.default_rng(1)
ok = np.r_[False, np.abs(np.diff(F['sim_t']) - 0.06) < 0.01] & (F['sim_t'] > st[0]) & (F['sim_t'] < st[-1])
mvi = np.nonzero(ok & (Z['npx'] >= 400) & (Z['speed'] > 0.1))[0]
# still-camera frames (truth step)
still = []
for i in np.nonzero(ok & (Z['npx'] >= 400) & (Z['speed'] >= 0.3))[0]:
    R1, C1 = pose_truth(i); R0, C0 = pose_truth(i - 1)
    ang = np.degrees(np.arccos(np.clip((np.trace(R1.T @ R0) - 1) / 2, -1, 1))) / 0.06
    if ang < 3 and np.linalg.norm(C1 - C0) < 0.005: still.append(i)
sel = rng.choice(mvi, min(N, len(mvi)), replace=False)
out = {}; drawn = []
for nm, idx, pf in (('robotd', sel, pose_robotd), ('truth', sel, pose_truth), ('still_truth', np.array(still, int), pose_truth)):
    rec = []
    for k, i in enumerate(idx):
        R1, C1 = pf(i); R0, C0 = pf(i - 1)
        a = cv2.cvtColor(cv2.imread(F['path'][i]), cv2.COLOR_BGR2RGB); b = cv2.cvtColor(cv2.imread(F['path'][i - 1]), cv2.COLOR_BGR2RGB)
        m = net(a, b, R1.T @ R0, R1.T @ (C0 - C1), R0.T @ np.array([0, 0, -1.0]), float(C0[2]), K)['mask'] > 0
        bm = box_mask(cv2.imread(F['path'][i])); rec.append(m[bm].mean() if bm.any() else 0.0)
        if nm != 'robotd' and k < 3:
            v = cv2.imread(F['path'][i]); w = v.copy(); w[m] = (0, 0, 255); w[bm & ~m] = (0.6 * w[bm & ~m] + (0, 100, 0)).astype(np.uint8)
            p = f'/Users/samsung-pc/MicroduckLab/nav_work/nav/t7/netmask_{tag}_{nm}_f{i}.jpg'; cv2.imwrite(p, np.hstack([v, w])); drawn.append(p)
    rec = np.array(rec)
    out[nm] = dict(n=int(len(idx)), recall_p50=float(np.median(rec)) if len(rec) else None, recall_mean=float(rec.mean()) if len(rec) else None,
                   flagged_pct=float(100 * np.mean(rec > 0.02)) if len(rec) else None)
    print(nm, out[nm], flush=True)
json.dump(out, open(f'{RUNS}/{tag}.netcheck2.json', 'w'), indent=1)
print('drawn', drawn)
