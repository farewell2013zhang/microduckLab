"""t54/rend54.py TAG FRAMES_TXT OUT_NPZ (TWIN python, MuJoCo 3.10, no cv2): TRUE depth of the twin scene (seg44/render44 scene + mover)
at the logged truth poses, znear 1 cm (as t53/scan53). Portrait 360x640 render -> half res 180x320 (2x2 mean of INVERSE depth, as the
detector's INTER_AREA image), stored as inverse depth (1/m) float16, compressed. Also the mover mask (segmentation, half res, any of 2x2).
Frames without a known pose (pok 0) -> NaN."""
import sys, os, json, time, numpy as np, mujoco
N = '/Users/samsung-pc/MicroduckLab/nav_work/nav'; sys.path[:0] = [f'{N}/seg44']
import render44 as R
tag, ftxt, out = sys.argv[1], sys.argv[2], sys.argv[3]
fr = np.array(sorted(set(int(x) for x in open(ftxt).read().split())), int)
seed = int(tag.split('_s')[-1]); mv = json.load(open(f'{N}/t34/mover_l_s{seed}.json'))
m, cid = R.build(mv); m.vis.map.znear = 0.01 / m.stat.extent
d = mujoco.MjData(m); r = mujoco.Renderer(m, height=R.H, width=R.W); mg = m.geom('mover_geom').id
T = np.load(f'{N}/t34/truth/{tag}.truth19.npz')['sim_t']
st, a, b, c = R.reads(tag); mt, mx, my, myaw = R.mover_track(tag)
ID = np.full((len(fr), 320, 180), np.nan, np.float16); MB = np.zeros((len(fr), 320, 180), bool); t0 = time.time()
for j, i in enumerate(fr):
    tt = T[i] + R.OFF_DEF
    if not (st[0] <= tt <= st[-1]): continue
    q = b(tt); q /= np.linalg.norm(q); d.qpos[:3] = a(tt); d.qpos[3:7] = q; d.qpos[7:21] = c(tt)
    x, y, yw = np.interp(T[i], mt, mx), np.interp(T[i], mt, my), np.interp(T[i], mt, myaw)
    d.mocap_pos[0] = [x, y, 0.0]; d.mocap_quat[0] = [np.cos(yw / 2), 0, 0, np.sin(yw / 2)]
    mujoco.mj_forward(m, d)
    r.disable_segmentation_rendering(); r.enable_depth_rendering(); r.update_scene(d, camera=cid); dep = r.render().copy()
    r.disable_depth_rendering(); sg = R.seg_render(r, d, cid)
    dep = np.rot90(dep, R.ROT); mk = np.rot90((sg[..., 0] == mg) & (sg[..., 1] == mujoco.mjtObj.mjOBJ_GEOM), R.ROT)
    inv = 1.0 / np.maximum(dep, 1e-3)
    ID[j] = inv.reshape(320, 2, 180, 2).mean((1, 3)).astype(np.float16); MB[j] = mk.reshape(320, 2, 180, 2).any((1, 3))
    if j % 200 == 0: print(f'{tag} {j}/{len(fr)} {time.time() - t0:.0f}s', flush=True)
np.savez_compressed(out, frames=fr, inv=ID, mover=np.packbits(MB, axis=-1))
print(f'DONE {tag} {len(fr)} frames {time.time() - t0:.0f}s -> {out}', flush=True)
