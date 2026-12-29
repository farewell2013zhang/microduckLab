"""t15/src.py TAG [EVERY]: T15 step 1 - where does the twin's camera-step error come from?
Per frame pair (one camera period apart) three camera steps: fk (truth FK of the twin's own reads at the render sim time,
t15/fk_truth.py), tw (twin val clips' pose: truth trunk + robotd head at stamp+lag, t13b/twinio), rb (what the robot has:
robotd head + odometry yaw + gravity, t7q/common). For each: picture residual (phase correlation of the floor-carried frame,
net size 90x160, px) and the picture-based correction (t15/stepfix). Error decomposition vs fk; head-yaw timing check.
Out: res/src_TAG.npz + short summary."""
import sys, json, numpy as np, cv2
N = '/Users/samsung-pc/MicroduckLab/nav_work/nav'
for p in (f'{N}/t15', f'{N}/t13b', f'{N}/t7', f'{N}/g7'): sys.path.insert(0, p)
import twinio, stepfix as SF
from load import robotd_at
from cam import cam_pose, F as FPX, CX, CY
tag = sys.argv[1]; every = int(sys.argv[2]) if len(sys.argv) > 2 else 2
F, Z, pose_tw, ok = twinio.setup(tag)
D = twinio.load(tag, twinio.runs_of(tag)); R = D['R']; T = D['T']
sy = json.load(open(f'{twinio.runs_of(tag)}/{tag}.sync.json'))
S = robotd_at(R, F['stamp_mono'] + sy['head_lag_ms'] * 1e6)
P = np.array([[0, 0, 1.0], [-1, 0, 0], [0, -1, 0]])
def pose_rb(i):
    hd = {'now_quat': S['tq'][i], 'now_grav': S['grav'][i], 'now_h': float(S['th'][i]), 'tof_pos': S['tpos'][i]}
    C, Rwc = cam_pose(hd, S['odom'][i][0], S['odom'][i][1], S['odom'][i][2], now=True); return Rwc @ P, C
fk = np.load(f'{N}/t15/res/fk_{tag}.npz'); assert len(fk['sim_t']) == len(F['sim_t']) and np.allclose(fk['sim_t'], F['sim_t'])
# MuJoCo camera axes -> saved picture's cv2 axes: one fixed rotation M (Procrustes vs tw on still-head frames)
A = sum(fk['Rc'][i].T @ pose_tw(i)[0] for i in range(0, len(F['sim_t']), 25) if ok[i])
U, _, Vt = np.linalg.svd(A); M = U @ Vt
def pose_fk(i): return fk['Rc'][i] @ M, fk['C'][i]
dM = [np.degrees(np.linalg.norm(cv2.Rodrigues((fk['Rc'][i] @ M).T @ pose_tw(i)[0])[0])) for i in range(0, len(F['sim_t']), 25) if ok[i]]
print(f'{tag}: M fit, |fk vs tw orientation| med {np.median(dM):.2f} p90 {np.percentile(dM, 90):.2f} deg')
W, H = 90, 160; K = np.array([[FPX, 0, CX], [0, FPX, CY], [0, 0, 1.0]]); K[:2] *= W / 360.0
def small(i):
    g = cv2.imread(F['path'][i], cv2.IMREAD_GRAYSCALE); return cv2.resize(g, (W, H), interpolation=cv2.INTER_AREA).astype(np.float32)
def step(pose, i):
    R1, C1 = pose(i); R0, C0 = pose(i - 1)
    return R1.T @ R0, R1.T @ (C0 - C1), R0.T @ np.array([0, 0, -1.0]), max(float(C0[2]), 0.05)
rv = lambda Rm: np.degrees(cv2.Rodrigues(Rm)[0][:, 0])
rows = []
idx = [i for i in range(1, len(F['sim_t'])) if ok[i]][::every]
for i in idx:
    a, b = small(i - 1), small(i)
    st = {k: step(p, i) for k, p in (('fk', pose_fk), ('tw', pose_tw), ('rb', pose_rb))}
    r = [np.linalg.norm(rv(st['fk'][0]))]
    for k in ('fk', 'tw', 'rb'):
        rel, stp, nrm, hg = st[k]
        R2, inf = SF.refine(a, b, rel, stp, nrm, hg, K)
        e = rv(st['fk'][0] @ rel.T)           # truth correction (camera frame, deg)
        r += [inf['dx0'], inf['dy0'], inf['r0'], inf['dx'], inf['dy'], *inf['rot'], *e]
    rows.append([i, float(fk['exact'][i] and fk['exact'][i - 1])] + r)
X = np.array(rows)
np.savez(f'{N}/t15/res/src_{tag}.npz', X=X, cols=np.array(['i', 'exact', 'rot'] + [f'{k}_{c}' for k in ('fk', 'tw', 'rb') for c in ('dx0', 'dy0', 'r0', 'dx', 'dy', 'cx', 'cy', 'cz', 'ex', 'ey', 'ez')]))
rot = X[:, 2]; fast = rot >= 1.0
print(f'pairs {len(X)}, rot>=1deg {fast.sum()}, both-exact {int(X[:,1].sum())}')
for j, k in enumerate(('fk', 'tw', 'rb')):
    o = 3 + 11 * j
    res0 = np.hypot(X[:, o], X[:, o + 1]); res1 = np.hypot(X[:, o + 3], X[:, o + 4]); g = X[:, o + 2] > 0.08
    E = X[:, o + 8:o + 11]; Cc = X[:, o + 5:o + 8]
    en = np.linalg.norm(E[:, :2], axis=1)
    cxy = [np.corrcoef(Cc[fast & g, c], E[fast & g, c])[0, 1] if k != 'fk' else np.nan for c in (0, 1)]
    after = np.linalg.norm((E - Cc)[:, :2], axis=1)
    print(f'{k}: resid px med {np.median(res0[g]):.2f} (fast {np.median(res0[g & fast]):.2f}, p90 {np.percentile(res0[g & fast], 90):.2f}) -> refined {np.median(res1[g]):.2f} (fast {np.median(res1[g & fast]):.2f}) | '
          f'true step err xy deg med {np.median(en):.2f} fast {np.median(en[fast]):.2f} rel {np.median(en[fast] / rot[fast]):.2f} sd-yaw {np.std(E[fast,1]):.2f} sd-pitch {np.std(E[fast,0]):.2f} roll sd {np.std(E[fast,2]):.2f} | '
          f'img corr vs true err r_x {cxy[0]:.2f} r_y {cxy[1]:.2f}; err after refine med {np.median(after):.2f} fast {np.median(after[fast]):.2f}')
