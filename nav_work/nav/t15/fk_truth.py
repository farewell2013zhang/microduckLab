"""t15/fk_truth.py TAG RUNS (microduck_rl venv, mujoco): truth camera pose at every saved frame's render sim time, by forward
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
Rc, C, Rt, ex = [], [], [], []
for t in ft + OFF:
    q = li(qu, t); q /= np.linalg.norm(q)
    d.qpos[:3] = li(tr, t); d.qpos[3:7] = q; d.qpos[7:21] = li(jt, t)
    mujoco.mj_kinematics(m, d); mujoco.mj_camlight(m, d)
    Rc.append(d.cam_xmat[cid].reshape(3, 3).copy()); C.append(d.cam_xpos[cid].copy())
    Rt.append(d.xmat[1].reshape(3, 3).copy()); ex.append(np.min(np.abs(st - t)) < 1e-6)
np.savez(f'/Users/samsung-pc/MicroduckLab/nav_work/nav/t15/res/fk_{tag}' + (f'_o{int(OFF*1e3)}' if OFF else '') + '.npz', sim_t=ft, Rc=np.array(Rc), C=np.array(C), Rt=np.array(Rt), exact=np.array(ex))
print(tag, 'frames', len(ft), 'exact', int(np.sum(ex)), 'reads', len(st))
