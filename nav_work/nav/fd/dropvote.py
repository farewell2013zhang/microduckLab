# Offline: why false drops. Cast the twin's 64 rays at the TRUE pose every frame of RUN, label zones as
# vnav tof::project does, inject the L3 ToF error (sigma, lost, wrong), count floor/obstacle/drop votes per
# 5 cm world cell, apply the map rule, compare drop cells with the true stair hole.
# Saves raw per-frame zone data (clean) to OUT.npz so rule variants can be tried without re-casting.
import json, sys, math, numpy as np, mujoco
sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/repos/microduck_rl/src')
from mjlab_microduck.sim.tof import Tof
from mjlab_microduck.sim.body_server import HOME_POSE, JOINT_NAMES, HOME_TRUNK_Z
run, out = sys.argv[1], sys.argv[2]
step = int(sys.argv[3]) if len(sys.argv) > 3 else 1
m = mujoco.MjModel.from_xml_path('/Users/samsung-pc/MicroduckLab/repos/microduck_rl/src/mjlab_microduck/robot/microduck/scene_apartment.xml')
d = mujoco.MjData(m)
J = lambda n: m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n)]
free = [j for j in range(m.njnt) if m.jnt_type[j] == 0]
body_of = {mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, m.jnt_bodyid[j]): m.jnt_qposadr[j] for j in free}
duck = [b for b in body_of if not b.startswith(('obj_', 'ball_'))][0]
small = [n for n in body_of if n.startswith(('obj_', 'ball_'))]
tof = Tof(m, mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, 'tof'))
for n, v in zip(JOINT_NAMES, HOME_POSE): d.qpos[J(n)] = v
R = [json.loads(l) for l in open(run) if l.startswith('{"d_odom')][::step]
M = [json.loads(l) for l in open(run[:-6] + '.mov.jsonl')]
mt = np.array([x['sim_t'] for x in M])
a = body_of[duck]; g = np.zeros(1, np.int32)
O = np.zeros((len(R), 3)); D = np.zeros((len(R), 64, 3)); Rg = np.full((len(R), 64), -1.0)
for k, r in enumerate(R):
    tr = r['truth']; mv = M[min(np.searchsorted(mt, r['sim_t']), len(M) - 1)]['movables']
    d.qpos[a:a+3] = [tr[0], tr[1], HOME_TRUNK_Z]; h = tr[2] / 2; d.qpos[a+3:a+7] = [math.cos(h), 0, 0, math.sin(h)]
    for n in small:
        p = body_of[n]; x, y = mv[n + '_geom'][:2]; d.qpos[p:p+3] = [x, y, 0]; d.qpos[p+3:p+7] = [1, 0, 0, 0]
    mujoco.mj_forward(m, d)
    o = d.site_xpos[tof.site].copy(); W = d.site_xmat[tof.site].reshape(3, 3) @ tof.directions.T
    O[k] = o; D[k] = W.T
    for z in range(64):
        Rg[k, z] = mujoco.mj_ray(m, d, o, np.ascontiguousarray(W[:, z]), None, 1, -1, g)
np.savez(out, O=O, D=D, R=Rg)
print(out, len(R), 'frames, sensor h median', np.median(O[:, 2]))
