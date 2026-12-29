# Geometric ToF replay: put the duck at its truth pose (home joints) and the movables at their logged
# positions, cast the twin's 64 rays, and report which zones meet a small movable and how vnav would
# label them (Hit if the hit point is above 0.15 x sensor height, else Floor).
import json, sys, math, numpy as np, mujoco
sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/repos/microduck_rl/src')
from mjlab_microduck.sim.tof import Tof
from mjlab_microduck.sim.body_server import HOME_POSE, JOINT_NAMES, HOME_TRUNK_Z
run = sys.argv[1]; near = float(sys.argv[2]) if len(sys.argv) > 2 else 1.2
m = mujoco.MjModel.from_xml_path('/Users/samsung-pc/MicroduckLab/repos/microduck_rl/src/mjlab_microduck/robot/microduck/scene_apartment.xml')
d = mujoco.MjData(m)
J = lambda n: m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n)]
free = [j for j in range(m.njnt) if m.jnt_type[j] == 0]
body_of = {mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, m.jnt_bodyid[j]): m.jnt_qposadr[j] for j in free}
duck = [b for b in body_of if not b.startswith(('obj_', 'ball_'))][0]
small = [n for n in body_of if n.startswith(('obj_', 'ball_'))]
gid = {mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, n + '_geom'): n for n in small}
tof = Tof(m, mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, 'tof'))
for n, v in zip(JOINT_NAMES, HOME_POSE): d.qpos[J(n)] = v
R = [json.loads(l) for l in open(run) if l.startswith('{"d_odom')]
M = [json.loads(l) for l in open(run[:-6] + '.mov.jsonl')]
mt = np.array([x['sim_t'] for x in M])
zsz = {n: (0.04 if n.startswith('ball') else 0.035) for n in small}
stats = {n: dict(frames=0, seen=0, hit=0, floor=0, hs=[], rs=[], close=0) for n in small}
a = body_of[duck]; sens_h = []
for r in R:
    tr = r['truth']; mv = M[min(np.searchsorted(mt, r['sim_t']), len(M) - 1)]['movables']
    cand = [n for n in small if math.hypot(mv[n + '_geom'][0] - tr[0], mv[n + '_geom'][1] - tr[1]) < near]
    if not cand: continue
    d.qpos[a:a+3] = [tr[0], tr[1], HOME_TRUNK_Z]; h = tr[2] / 2; d.qpos[a+3:a+7] = [math.cos(h), 0, 0, math.sin(h)]
    for n in small:
        p = body_of[n]; x, y = mv[n + '_geom']; d.qpos[p:p+3] = [x, y, 0]; d.qpos[p+3:p+7] = [1, 0, 0, 0]
    mujoco.mj_forward(m, d)
    o = d.site_xpos[tof.site].copy(); sens_h.append(o[2]); W = d.site_xmat[tof.site].reshape(3, 3) @ tof.directions.T
    for n in cand: stats[n]['frames'] += 1
    got = set(); g = np.zeros(1, np.int32)
    for z in range(64):
        dist = mujoco.mj_ray(m, d, o, np.ascontiguousarray(W[:, z]), None, 1, -1, g)
        if dist < 0 or g[0] not in gid: continue
        n = gid[g[0]]; p = o + dist * W[:, z]; got.add(n)
        hor = math.hypot(*(p[:2] - o[:2]))
        if hor < 0.10: stats[n]['close'] += 1
        elif p[2] > 0.15 * o[2]: stats[n]['hit'] += 1; stats[n]['hs'].append(p[2]); stats[n]['rs'].append(hor)
        else: stats[n]['floor'] += 1
    for n in got: stats[n]['seen'] += 1
print(f'{run.split("/")[-1]}: sensor height {np.median(sens_h):.3f} m (floor test: hit above {0.15*np.median(sens_h)*100:.1f} cm)')
for n, s in stats.items():
    if s['frames']:
        hs = np.array(s['hs']); rs = np.array(s['rs'])
        print(f"  {n}: frames within {near} m {s['frames']}, frames any ray on it {s['seen']}, ray hits as Hit {s['hit']} as Floor {s['floor']} too close {s['close']}"
              + (f", hit h {hs.min()*100:.1f}-{hs.max()*100:.1f} cm, range {rs.min():.2f}-{rs.max():.2f} m" if len(hs) else ''))
