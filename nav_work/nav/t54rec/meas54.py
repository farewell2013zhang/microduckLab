"""t54rec/meas54.py TAG [t0 t1] [RUNSDIR]: camera pose (render44 splines of the logged trunk pose + joints, MuJoCo kinematics, head camera) at the frame stamps
-> camera translation (mm) and rotation (deg): frame-to-frame (66 ms) median/p90, and peak-to-peak over sliding 1 s and 5 s windows (translation = max pairwise
distance of the positions in the window, rotation = max angle between orientations), plus the whole-recording spread about the median pose. Window t0..t1 in sim s."""
import sys, json, numpy as np, mujoco
sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/seg44')
import render44 as R
N = '/Users/samsung-pc/MicroduckLab/nav_work/nav'
tag = sys.argv[1]; t0 = float(sys.argv[2]) if len(sys.argv) > 2 else 30.0; t1 = float(sys.argv[3]) if len(sys.argv) > 3 else 1e9
RD = sys.argv[4] if len(sys.argv) > 4 else f'{N}/t54rec/runs'; R.RUNS = RD
seed = int(tag.split('_s')[-1]); mv = json.load(open(f'{N}/t34/mover_l_s{seed}.json'))
m, cid = R.build(mv); d = mujoco.MjData(m)
st, Str, Squ, Sjt = R.reads(tag)
T = np.arange(max(t0, st[0] + 1), min(t1, st[-1] - 1), 1 / 15.0)
C = np.zeros((len(T), 3)); Rm = np.zeros((len(T), 3, 3))
for i, t in enumerate(T):
    q = Squ(t); q /= np.linalg.norm(q)
    d.qpos[:3] = Str(t); d.qpos[3:7] = q; d.qpos[7:21] = Sjt(t)
    mujoco.mj_kinematics(m, d); mujoco.mj_camlight(m, d)
    C[i] = d.cam_xpos[cid]; Rm[i] = d.cam_xmat[cid].reshape(3, 3)
def ang(Ra, Rb):
    c = (np.trace(Ra.T @ Rb) - 1) / 2; return np.degrees(np.arccos(np.clip(c, -1, 1)))
def pct(x): return f'{np.median(x):.2f}/{np.percentile(x, 90):.2f}'
dt = np.linalg.norm(np.diff(C, axis=0), axis=1) * 1e3; da = np.array([ang(Rm[i], Rm[i + 1]) for i in range(len(T) - 1)])
out = [f'{tag} [{T[0]:.0f}, {T[-1]:.0f}] s, {len(T)} samples @15 Hz (head camera, world frame)', f'frame-to-frame translation mm median/p90 {pct(dt)}, rotation deg {pct(da)}']
for W in (1.0, 5.0):
    k = int(W * 15); tp, rp = [], []
    for i in range(0, len(T) - k, 5):
        c = C[i:i + k + 1]; tp.append(np.max(np.linalg.norm(c[:, None] - c[None], axis=2)) * 1e3)
        rr = Rm[i:i + k + 1:2]; rp.append(max(ang(rr[a], rr[b]) for a in range(len(rr)) for b in range(a + 1, len(rr))))
    out.append(f'{W:.0f} s window peak-to-peak: translation mm median/p90 {pct(tp)}, rotation deg {pct(rp)}')
cm = np.median(C, axis=0); out.append(f'whole window: position spread about the median (mm) median/p90 {pct(np.linalg.norm(C - cm, axis=1) * 1e3)}; '
    f'horizontal peak-to-peak {np.ptp(C[:, 0]) * 1e3:.0f} x {np.ptp(C[:, 1]) * 1e3:.0f} mm, height {np.ptp(C[:, 2]) * 1e3:.0f} mm')
print('\n'.join(out))
