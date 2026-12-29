"""T18 partB: truth depth + segmentation of the static twin scene at the truth camera pose (cubic FK of truth reads at render
sim time, = t15 fkr_c0), portrait 90x160 (net res), for every STEP-th cached net frame (+ extra frames). Movables placed from
TAG.mov.jsonl. Mover NOT rendered (truth mask from t7/truth.py truth_v). rl venv. Out: depth_TAG.npz (dep float16 z-depth m,
geom int16, i, C)."""
import sys, os, json, glob, numpy as np, mujoco
sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/t7')
from load import load
from scipy.interpolate import CubicSpline
tag = sys.argv[1]; STEP = int(sys.argv[2]); extra = [int(a) for a in sys.argv[3:]]
RUNS = '/Users/samsung-pc/MicroduckLab/nav_work/nav/t9/runs'
m = mujoco.MjModel.from_xml_path('/Users/samsung-pc/MicroduckLab/repos/microduck_rl/src/mjlab_microduck/robot/microduck/scene_apartment.xml')
d = mujoco.MjData(m); cid = m.camera('head_camera').id
fx_ = np.zeros(4); mujoco.mju_mulQuat(fx_, m.cam_quat[cid].copy(), np.array([0.0, 1.0, 0.0, 0.0])); m.cam_quat[cid] = fx_
D = load(tag, RUNS); T = D['T']; F = D['F']
st = T['st']; o = np.argsort(st); st = st[o]; tr = T['trunk'][o]; qu = T['quat'][o]; jt = np.array([r['cs']['tq'][:14] for r in T['rows']])[o]
for k in range(1, len(qu)):
    if qu[k] @ qu[k-1] < 0: qu[k] = -qu[k]
u_, k_ = np.unique(st, return_index=True)
S = [CubicSpline(u_, a[k_], axis=0) for a in (tr, qu, jt)]
# net frames in the cache
ids = []
for f in sorted(glob.glob(f'/Users/samsung-pc/MicroduckLab/nav_work/nav/t13a/cache/{tag}.c*.npz')):
    z = np.load(f); ids += [int(z[f'i_{j}']) for j in range(int(z['n']))]
sel = sorted(set(ids[::STEP]) | set(extra))
mv = [json.loads(l) for l in open(f'{RUNS}/{tag}.mov.jsonl')]
mvt = np.array([r['sim_t'] for r in mv])
r = mujoco.Renderer(m, 90, 160)
deps, gs, Cs = [], [], []
for i in sel:
    t = F['sim_t'][i]
    q = S[1](t); q /= np.linalg.norm(q)
    d.qpos[:3] = S[0](t); d.qpos[3:7] = q; d.qpos[7:21] = S[2](t)
    k = max(int(np.searchsorted(mvt, t, 'right')) - 1, 0)
    for nm, xy in mv[k]['movables'].items():
        if not nm.endswith('_geom') or nm.startswith('mover'): continue
        b = m.body(nm[:-5]); a = m.jnt_qposadr[b.jntadr[0]]; d.qpos[a:a + 2] = xy
    mujoco.mj_kinematics(m, d); mujoco.mj_camlight(m, d)
    r.enable_depth_rendering(); r.update_scene(d, camera='head_camera'); dep = r.render(); r.disable_depth_rendering()
    r.enable_segmentation_rendering(); r.update_scene(d, camera='head_camera'); sg = r.render(); r.disable_segmentation_rendering()
    g = np.where(sg[..., 1] == int(mujoco.mjtObj.mjOBJ_GEOM), sg[..., 0], -1)
    deps.append(np.rot90(dep, 3).astype(np.float16)); gs.append(np.rot90(g, 3).astype(np.int16)); Cs.append(d.cam_xpos[cid].copy())
gb = [m.body(m.geom_bodyid[j]).name + '/' + (m.geom(j).name or '') for j in range(m.ngeom)]
np.savez_compressed(f'depth_{tag}.npz', dep=np.array(deps), geom=np.array(gs), i=np.array(sel), C=np.array(Cs), gnames=np.array(gb))
print(tag, 'rendered', len(sel), 'of', len(ids))
