"""t19 copy (outputs/inputs in t19/res). t15/realstep.py TAG: T15 'realistic step' poses per frame (cv2 axes, same world as MuJoCo, z up) for trk_r15 REALSTEP.
truth = FK of the twin's truth reads at the render sim time, cubic spline between reads (res/fkr_TAG_c0.npz: fk_real.py
RS_INTERP=cubic RS_D0_MS=0 RS_J_MS=0 RS_SUF=_c0; linear interpolation was 2 px off between reads);
real  = FK at t - d (d = 5 ms + N(0, 2 ms), res/fkr_TAG_c.npz: RS_INTERP=cubic RS_SUF=_c) + camera-level sensor errors from vision-sim/sensor_model.py
GUESS sizes: encoder rounding (uniform +-0.044 deg per axis x/y), play AR(1) 0.2 deg tau 1 s (x/y), gyro yaw bias 0.1 deg/s
(world z, accumulated). Rolling shutter: not simulated (twin pictures are global shutter; its mean is the mid-readout
timestamp convention = part of the 5 ms offset). MuJoCo->cv2 camera axes M: Procrustes vs twin pose (as src.py).
Out res/rs_TAG.npz: Rt_cv, Ct (truth), Rr_cv, Cr (real). Prints step-error and picture-residual summary (fast pairs)."""
import sys, json, numpy as np, cv2
N = '/Users/samsung-pc/MicroduckLab/nav_work/nav'
for p in (f'{N}/t15', f'{N}/t13b', f'{N}/t7', f'{N}/g7'): sys.path.insert(0, p)
import twinio, stepfix as SF
from load import robotd_at
from cam import cam_pose, F as FPX, CX, CY
tag = sys.argv[1]
F, Z, pose_tw, ok = twinio.setup(tag)
import os
f0 = np.load(f'{N}/t19/res/' + f'fkr_{tag}_' + os.environ.get('RS_TRUTH', 'c0') + '.npz'); fr = np.load(f'{N}/t19/res/' + f'fkr_{tag}_' + os.environ.get('RS_REAL', 'c') + '.npz')
EXA = f0['exact']  # t19: exact flags of the zero-delay cubic FK (identical to t15 fk0 on t9b)
n = len(F['sim_t']); assert len(f0['sim_t']) == n and np.allclose(f0['sim_t'], F['sim_t'])
A = sum(f0['Rc'][i].T @ pose_tw(i)[0] for i in range(0, n, 25) if ok[i]); U, _, Vt = np.linalg.svd(A); M = U @ Vt
print(tag, 'M vs diag(1,-1,-1) deg', round(float(np.degrees(np.linalg.norm(cv2.Rodrigues(M @ np.diag([1., -1, -1]))[0]))), 2))
rng = np.random.default_rng(1515); dt = 0.06
a = np.exp(-dt / 1.0); play = np.zeros(2); ENC = np.radians(0.088); PLAY = np.radians(0.2); BIAS = np.radians(0.1)
Rt_cv = f0['Rc'] @ M; Ct = f0['C']; Rr = []; 
for i in range(n):
    play = a * play + np.sqrt(1 - a * a) * rng.normal(0, PLAY, 2)
    e = np.r_[play + rng.uniform(-ENC / 2, ENC / 2, 2), 0.0]
    yb = BIAS * (F['sim_t'][i] - F['sim_t'][0])
    Rz = cv2.Rodrigues(np.array([0, 0, yb]))[0]
    Rr.append(Rz @ (fr['Rc'][i] @ M) @ cv2.Rodrigues(e)[0])
Rr_cv = np.array(Rr); Cr = fr['C']
np.savez(f'{N}/t19/res/rs_{tag}' + os.environ.get('RS_OUT', '') + '.npz', Rt_cv=Rt_cv, Ct=Ct, Rr_cv=Rr_cv, Cr=Cr, sim_t=F['sim_t'])
# summary: step error vs truth (real, robot-side logged rb) and picture residual on a sample
R = twinio.load(tag, twinio.runs_of(tag))['R']; sy = json.load(open(f'{twinio.runs_of(tag)}/{tag}.sync.json'))
S = robotd_at(R, F['stamp_mono'] + sy['head_lag_ms'] * 1e6); P = np.array([[0, 0, 1.0], [-1, 0, 0], [0, -1, 0]])
def prb(i):
    hd = {'now_quat': S['tq'][i], 'now_grav': S['grav'][i], 'now_h': float(S['th'][i]), 'tof_pos': S['tpos'][i]}
    C, Rwc = cam_pose(hd, S['odom'][i][0], S['odom'][i][1], S['odom'][i][2], now=True); return Rwc @ P, C
rv = lambda Rm: np.degrees(np.linalg.norm(cv2.Rodrigues(Rm)[0]))
W, H = 90, 160; K = np.array([[FPX, 0, CX], [0, FPX, CY], [0, 0, 1.0]]); K[:2] *= W / 360.0
sm = lambda i: cv2.resize(cv2.imread(F['path'][i], cv2.IMREAD_GRAYSCALE), (W, H), interpolation=cv2.INTER_AREA).astype(np.float32)
rows = []
for i in [i for i in range(1, n) if ok[i]][::int(os.environ.get('RS_EVERY', '6'))]:
    st = lambda R1, C1, R0, C0: (R1.T @ R0, R1.T @ (C0 - C1), R0.T @ np.array([0, 0, -1.0]), max(float(C0[2]), 0.05))
    T_ = st(Rt_cv[i], Ct[i], Rt_cv[i - 1], Ct[i - 1]); Q = st(Rr_cv[i], Cr[i], Rr_cv[i - 1], Cr[i - 1])
    (b1, c1), (b0, c0) = prb(i), prb(i - 1); B = st(b1, c1, b0, c0)
    a0, a1 = sm(i - 1), sm(i); r = [i, rv(T_[0]), float(EXA[i] and EXA[i - 1])]
    for X in (T_, Q, B):
        dx, dy, rr, _ = SF.residual(a0, a1, *X, K); r += [rv(T_[0] @ X[0].T), np.hypot(dx, dy), rr]
    rows.append(r)
X = np.array(rows); fast = X[:, 1] >= 1.0; g = (X[:, 5] > 0.08)
for j, k in enumerate(('truth', 'real', 'rb')):
    e = X[:, 3 + 3 * j]; px = X[:, 4 + 3 * j]; ex = X[:, 2] > 0
    print(f'  {k:5s}: step err vs truth deg fast med {np.median(e[fast]):.3f} p90 {np.percentile(e[fast], 90):.3f} rel {np.median(e[fast] / X[fast, 1]):.3f} | resid px fast: exact med {np.median(px[g & fast & ex]):.2f} p90 {np.percentile(px[g & fast & ex], 90):.2f}, between reads med {np.median(px[g & fast & ~ex]):.2f} p90 {np.percentile(px[g & fast & ~ex], 90):.2f}')
print(f'  pairs {len(X)} fast {fast.sum()}')
