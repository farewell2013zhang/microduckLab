# votes.py RUN OBJ T_END: with truth pose, the twin rays up to T_END (s from start); per 5 cm world cell within 0.3 m
# of OBJ, obstacle (Hit) and floor votes as vnav labels them; SLAM rule obstacle = hits>=2 and 2*hits>=floor.
import json, sys, math, numpy as np, mujoco
sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/repos/microduck_rl/src')
from mjlab_microduck.sim.tof import Tof
from mjlab_microduck.sim.body_server import HOME_POSE, JOINT_NAMES, HOME_TRUNK_Z
run, obj, tend = sys.argv[1], sys.argv[2], float(sys.argv[3])
m = mujoco.MjModel.from_xml_path('/Users/samsung-pc/MicroduckLab/repos/microduck_rl/src/mjlab_microduck/robot/microduck/scene_apartment.xml'); d = mujoco.MjData(m)
J = lambda n: m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n)]
free = [j for j in range(m.njnt) if m.jnt_type[j] == 0]
body_of = {mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, m.jnt_bodyid[j]): m.jnt_qposadr[j] for j in free}
duck = [b for b in body_of if not b.startswith(('obj_', 'ball_'))][0]; small = [n for n in body_of if n != duck]
tof = Tof(m, mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, 'tof'))
for n, v in zip(JOINT_NAMES, HOME_POSE): d.qpos[J(n)] = v
R = [json.loads(l) for l in open(run) if l.startswith('{"d_odom')]; s0 = R[0]['sim_t']
M = [json.loads(l) for l in open(run[:-6] + '.mov.jsonl')]; mt = np.array([x['sim_t'] for x in M])
V = {}; a = body_of[duck]; g = np.zeros(1, np.int32); oid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, obj + '_geom')
first = None
for r in R:
    if r['sim_t'] - s0 > tend: break
    tr = r['truth']; mv = M[min(np.searchsorted(mt, r['sim_t']), len(M) - 1)]['movables']; ox, oy = mv[obj + '_geom']
    if math.hypot(ox - tr[0], oy - tr[1]) > 1.6: continue
    d.qpos[a:a+3] = [tr[0], tr[1], HOME_TRUNK_Z]; h = tr[2] / 2; d.qpos[a+3:a+7] = [math.cos(h), 0, 0, math.sin(h)]
    for n in small:
        p = body_of[n]; x, y = mv[n + '_geom']; d.qpos[p:p+3] = [x, y, 0]; d.qpos[p+3:p+7] = [1, 0, 0, 0]
    mujoco.mj_forward(m, d); o = d.site_xpos[tof.site].copy(); W = d.site_xmat[tof.site].reshape(3, 3) @ tof.directions.T
    for z in range(64):
        dist = mujoco.mj_ray(m, d, o, np.ascontiguousarray(W[:, z]), None, 1, -1, g)
        if dist < 0: continue
        p = o + dist * W[:, z]
        if math.hypot(p[0] - ox, p[1] - oy) > 0.3 or math.hypot(*(p[:2] - o[:2])) < 0.10: continue
        k = (math.floor(p[0] / 0.05), math.floor(p[1] / 0.05)); c = V.setdefault(k, [0, 0])
        if p[2] > 0.15 * o[2]: c[1] += 1; first = first or (r['sim_t'] - s0, g[0] == oid)
        else: c[0] += 1
print(f'{obj} at ({ox:.2f},{oy:.2f}) at t={tend}; first Hit vote at {first}')
ob = {k: c for k, c in V.items() if c[1] > 0}
for k, c in sorted(ob.items()):
    rule = c[1] >= 2 and 2 * c[1] >= c[0]
    print(f'  cell ({k[0]*0.05:.2f},{k[1]*0.05:.2f}) hits {c[1]} floor {c[0]} -> {"OBSTACLE" if rule else "floor/unknown"}')
