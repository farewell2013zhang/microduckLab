"""t61e/shadow/probe_shadow.py: why the twin's cast-shadow edge on the cylinder is a staircase that jumps.
Twin python (MuJoCo 3.10.0). Re-renders s282 frames with the twin camera pose; prints light/shadow settings; renders variants:
default, shadowsize x4, camera yaw +-0.3 deg, robot pose of a neighbour frame. Writes rgb npz for drawing elsewhere."""
import sys, json, numpy as np, mujoco
N = '/Users/samsung-pc/MicroduckLab/nav_work/nav'; sys.path.insert(0, f'{N}/seg44')
import render44 as R
tag = 't59c_l_s282'; FR = [int(x) for x in sys.argv[1].split(',')]
mv = json.load(open(f'{N}/t34/mover_l_s282.json')); m, cid = R.build(mv); m.vis.map.znear = 0.01 / m.stat.extent
lt = mv.get('light', {})
if 'dir' in lt: dv = np.array(lt['dir'], float); m.light_dir[0] = dv / np.linalg.norm(dv)
m.vis.headlight.diffuse[:] = np.array(m.vis.headlight.diffuse) * lt.get('head', 1.0)
print('mujoco', mujoco.__version__, 'extent', m.stat.extent, 'center', m.stat.center)
print('shadowsize', m.vis.quality.shadowsize, 'shadowclip', m.vis.map.shadowclip, 'shadowscale', m.vis.map.shadowscale, 'offsamples', m.vis.quality.offsamples)
for i in range(m.nlight):
    print('light', i, 'dir' , m.light_dir[i], 'pos', m.light_pos[i], 'castshadow', m.light_castshadow[i], 'directional', m.light_directional[i] if hasattr(m,'light_directional') else m.light_type[i], 'cutoff', m.light_cutoff[i])
T = np.load(f'{N}/t34/truth/{tag}.truth19.npz')['sim_t']; st, a, b, c = R.reads(tag); mt, mx, my, myaw = R.mover_track(tag)
def setpose(d, i):
    t = np.clip(T[i] + R.OFF_DEF, st[0], st[-1]); q = b(t); q /= np.linalg.norm(q)
    d.qpos[:3] = a(t); d.qpos[3:7] = q; d.qpos[7:21] = c(t)
    x, y, yw = np.interp(T[i], mt, mx), np.interp(T[i], mt, my), np.interp(T[i], mt, myaw)
    d.mocap_pos[0] = [x, y, 0.0]; d.mocap_quat[0] = [np.cos(yw/2), 0, 0, np.sin(yw/2)]; mujoco.mj_forward(m, d)
out = {}
for ss in (m.vis.quality.shadowsize, 4 * m.vis.quality.shadowsize):
    m.vis.quality.shadowsize = ss
    d = mujoco.MjData(m); r = mujoco.Renderer(m, height=R.H, width=R.W)
    for i in FR:
        setpose(d, i); r.update_scene(d, camera=cid); out[f'ss{ss}_f{i}'] = r.render().copy()
        if ss < 8192:
            # same robot/world state, camera rotated slightly: does the shadow staircase change with view only?
            cam = mujoco.MjvCamera(); cam.type = mujoco.mjtCamera.mjCAMERA_FREE
            r.update_scene(d, camera=cid); sc = r.scene
            gl = sc.camera[0]; pos0 = np.array(gl.pos); fw = np.array(gl.forward); up = np.array(gl.up)
            for dy in (-0.3, 0.3):
                ang = np.deg2rad(dy); k = up / np.linalg.norm(up)
                fw2 = fw*np.cos(ang) + np.cross(k, fw)*np.sin(ang) + k*np.dot(k, fw)*(1-np.cos(ang))
                r.update_scene(d, camera=cid)
                for j in range(2): r.scene.camera[j].forward[:] = fw2
                out[f'yaw{dy}_f{i}'] = r.render().copy()
    r.close()
np.savez_compressed('probe.npz', **out); print('saved', list(out)[:8], len(out))
