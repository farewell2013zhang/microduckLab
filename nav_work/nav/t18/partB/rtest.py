import sys, os, json, numpy as np, mujoco
sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/t7q'); sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/t7')
from load import load, RUNS
from scipy.interpolate import CubicSpline
tag = sys.argv[1]
m = mujoco.MjModel.from_xml_path('/Users/samsung-pc/MicroduckLab/repos/microduck_rl/src/mjlab_microduck/robot/microduck/scene_apartment.xml')
d = mujoco.MjData(m); cid = m.camera('head_camera').id
fx_ = np.zeros(4); mujoco.mju_mulQuat(fx_, m.cam_quat[cid].copy(), np.array([0.0, 1.0, 0.0, 0.0])); m.cam_quat[cid] = fx_
print('fovy', m.cam_fovy[cid], 'njnt', m.njnt, 'nq', m.nq)
D = load(tag, '/Users/samsung-pc/MicroduckLab/nav_work/nav/t9/runs'); T = D['T']; F = D['F']
st = T['st']; o = np.argsort(st); st = st[o]; tr = T['trunk'][o]; qu = T['quat'][o]; jt = np.array([r['cs']['tq'][:14] for r in T['rows']])[o]
for i in range(1, len(qu)):
    if qu[i] @ qu[i-1] < 0: qu[i] = -qu[i]
u_, k_ = np.unique(st, return_index=True)
S = [CubicSpline(u_, a[k_], axis=0) for a in (tr, qu, jt)]
r = mujoco.Renderer(m, 90, 160)
for i in [int(a) for a in sys.argv[2:]]:
    t = F['sim_t'][i]
    q = S[1](t); q /= np.linalg.norm(q)
    d.qpos[:3] = S[0](t); d.qpos[3:7] = q; d.qpos[7:21] = S[2](t)
    mujoco.mj_kinematics(m, d); mujoco.mj_camlight(m, d)
    r.update_scene(d, camera='head_camera'); img = r.render()
    r.enable_depth_rendering(); r.update_scene(d, camera='head_camera'); dep = r.render(); r.disable_depth_rendering()
    np.savez(f'rt_{i}.npz', img=img, dep=dep)
    print(i, dep.min(), dep.max())
