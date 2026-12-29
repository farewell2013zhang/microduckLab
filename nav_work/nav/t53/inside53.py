"""t53/inside53.py TAG: frames where the camera centre is inside (or < 1 cm from) the mover box (mover has no collision and can pass
through the duck: no camera can see that, such frames stay invalid)."""
import sys, json, numpy as np, mujoco
N = '/Users/samsung-pc/MicroduckLab/nav_work/nav'; sys.path.insert(0, f'{N}/seg44'); import render44 as R
tag = sys.argv[1]; seed = int(tag.split('_s')[-1]); mv = json.load(open(f'{N}/t34/mover_l_s{seed}.json'))
m, cid = R.build(mv); d = mujoco.MjData(m); T = np.load(f'{N}/t34/truth/{tag}.truth19.npz')['sim_t']
st, a, b, c = R.reads(tag); mt, mx, my, myaw = R.mover_track(tag); lx, ly, lz = mv['size']; bad = []
for i in range(len(T)):
    t = T[i] + R.OFF_DEF
    if not st[0] <= t <= st[-1]: continue
    q = b(t); q /= np.linalg.norm(q); d.qpos[:3] = a(t); d.qpos[3:7] = q; d.qpos[7:21] = c(t); mujoco.mj_kinematics(m, d); mujoco.mj_camlight(m, d)
    C = d.cam_xpos[cid]; x, y, yw = np.interp(T[i], mt, mx), np.interp(T[i], mt, my), np.interp(T[i], mt, myaw)
    p = C - [x, y, 0]; u = np.cos(yw) * p[0] + np.sin(yw) * p[1]; v = -np.sin(yw) * p[0] + np.cos(yw) * p[1]
    if abs(u) < lx / 2 + 0.01 and abs(v) < ly / 2 + 0.01 and -0.01 < p[2] < lz + 0.01: bad.append(i)
ev = []
for f in bad:
    if ev and f - ev[-1][1] <= 1: ev[-1][1] = f
    else: ev.append([f, f])
print(tag, len(bad), 'frames camera inside/within 1 cm of the box', [tuple(e) for e in ev])
