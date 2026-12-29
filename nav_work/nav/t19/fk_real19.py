"""t19 copy (outputs/inputs in t19/res). t15/fk_real.py TAG RUNS = fk_truth.py, but each frame is posed at t - d_i, d_i = D0 + N(0, J) (T15 realistic step,
robot camera-to-sensor delay: sensor_model GUESS fixed offset 5 ms + per-frame jitter 2 ms; env RS_D0_MS, RS_J_MS, RS_SEED). Out res/fkr_TAG.npz (+ d).
Orig doc: t15/fk_truth.py TAG RUNS (microduck_rl venv, mujoco): truth camera pose at every saved frame's render sim time, by forward
kinematics of the twin's own truth reads (body op 'read': trunk pos + quat + 14 joints, every 60-120 ms), interpolated in sim
time to the frame (joints linear, quat nlerp). Also FK at the exact read times (for the frames whose sim time equals a read).
Out: t15/res/fk_TAG.npz: sim_t (frames), Rc (MuJoCo camera xmat, world-from-cam, MuJoCo axes), C, Rt (trunk), exact (bool)."""
import sys, json, numpy as np, mujoco
import os
tag, runs = sys.argv[1], sys.argv[2]; OFF = float(os.environ.get('OFF_MS', '0')) / 1e3
m = mujoco.MjModel.from_xml_path('/Users/samsung-pc/MicroduckLab/repos/microduck_rl/src/mjlab_microduck/robot/microduck/scene_apartment.xml')
d = mujoco.MjData(m); cid = m.camera('head_camera').id
st, tr, qu, jt = [], [], [], []
for l in open(f'{runs}/{tag}.jsonl'):
    if '"cs"' not in l: continue
    try: r = json.loads(l)
    except ValueError: continue
    c = r['cs']
    if c.get('st') is None or not c.get('tq'): continue
    st.append(c['st']); tr.append(c['trunk']); qu.append(c['q']); jt.append(c['tq'][:14])
st, tr, qu, jt = map(np.array, (st, tr, qu, jt))
o = np.argsort(st); st, tr, qu, jt = st[o], tr[o], qu[o], jt[o]
for i in range(1, len(qu)):
    if qu[i] @ qu[i - 1] < 0: qu[i] = -qu[i]
# frames: sim time from the stamps file (same as t7/load.py)
ix = np.loadtxt(f'{runs}/{tag}_frames/index.txt', dtype=np.int64); sp = np.loadtxt(f'{runs}/stamps_{tag}.txt')
port = ix[0, 0]; dd = {int(a[1]): a[3] for a in sp[sp[:, 0] == port]}
sv = ix[ix[:, 2] >= 0]; sv = sv[np.array([int(s) in dd for s in sv[:, 1]])]
ft = np.array([dd[int(s)] for s in sv[:, 1]])
li = lambda a, t: np.array([np.interp(t, st, a[:, j]) for j in range(a.shape[1])])
if os.environ.get('RS_INTERP') == 'cubic':   # T15: smooth (C2) interpolation between the 60-120 ms truth reads instead of linear
    from scipy.interpolate import CubicSpline, PchipInterpolator
    IP = CubicSpline if os.environ.get('RS_KIND', 'cubic') == 'cubic' else PchipInterpolator
    _u, _k = np.unique(st, return_index=True)
    _sp = {id(a): IP(_u, a[_k], axis=0) for a in (tr, qu, jt)}
    li = lambda a, t: _sp[id(a)](t)
Rc, C, Rt, ex = [], [], [], []
rng = np.random.default_rng(int(os.environ.get('RS_SEED', '15')))
DL = float(os.environ.get('RS_D0_MS', '5')) / 1e3 + rng.normal(0, float(os.environ.get('RS_J_MS', '2')) / 1e3, len(ft))
for t in ft + OFF - DL:
    q = li(qu, t); q /= np.linalg.norm(q)
    d.qpos[:3] = li(tr, t); d.qpos[3:7] = q; d.qpos[7:21] = li(jt, t)
    mujoco.mj_kinematics(m, d); mujoco.mj_camlight(m, d)
    Rc.append(d.cam_xmat[cid].reshape(3, 3).copy()); C.append(d.cam_xpos[cid].copy())
    Rt.append(d.xmat[1].reshape(3, 3).copy()); ex.append(np.min(np.abs(st - t)) < 1e-6)
np.savez(f'/Users/samsung-pc/MicroduckLab/nav_work/nav/t19/res/fkr_{tag}' + os.environ.get('RS_SUF', '') + '.npz', d=DL, sim_t=ft, Rc=np.array(Rc), C=np.array(C), Rt=np.array(Rt), exact=np.array(ex))
print(tag, 'frames', len(ft), 'exact', int(np.sum(ex)), 'reads', len(st))
