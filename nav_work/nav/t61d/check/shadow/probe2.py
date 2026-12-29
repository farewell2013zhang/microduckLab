"""t61e/shadow/probe2.py: does the shadow staircase depend on the camera? Same world, camera (robot base) moved 0/1/2/3 mm sideways.
If the shadow map were fixed in the world, 1 mm would change almost nothing; MuJoCo centres the directional-light shadow box on the
camera, so its texel grid moves with the camera and the staircase re-quantises."""
import sys, json, numpy as np, mujoco
exec(open('probe_shadow.py').read().split('out = {}')[0].replace("FR = [int(x) for x in sys.argv[1].split(',')]", "FR = [6270]"))
d = mujoco.MjData(m); out = {}
for ss in (4096, 16384):
    m.vis.quality.shadowsize = ss; r = mujoco.Renderer(m, height=R.H, width=R.W)
    for dx in (0.0, 0.001, 0.002, 0.003, 0.01):
        setpose(d, 6270); d.qpos[1] += dx; mujoco.mj_forward(m, d); r.update_scene(d, camera=cid); out[f'ss{ss}_dx{dx}'] = r.render().copy()
    r.close()
np.savez_compressed('probe2.npz', **out)
for ss in (4096, 16384):
    a = out[f'ss{ss}_dx0.0'].astype(int)
    print(ss, [(dx, int((np.abs(a - out[f'ss{ss}_dx{dx}']).max(-1) > 40).sum())) for dx in (0.001, 0.002, 0.003, 0.01)])
