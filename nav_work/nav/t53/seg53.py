"""t53/seg53.py TAG (twin python): geom-id maps (render coords 360x640 landscape, int16, -1 = not a geom) at znear default and 1 cm for
every frame compose53 v1 touched (res/compose53_TAG.jsonl) -> rend/TAG/gNNNNNN.npz (gd, g1, mover geom id). Segmentation only, one
renderer per process (mixing RGB and segmentation renders garbles ids on this Mac)."""
import sys, os, json, numpy as np, mujoco
N = '/Users/samsung-pc/MicroduckLab/nav_work/nav'; sys.path[:0] = [f'{N}/seg44']
import render44 as R
tag = sys.argv[1]; fr = [json.loads(l)['i'] for l in open(f'{N}/t53/res/compose53_{tag}.jsonl')]
seed = int(tag.split('_s')[-1]); mv = json.load(open(f'{N}/t34/mover_l_s{seed}.json'))
m, cid = R.build(mv); zdef = float(m.vis.map.znear); z1 = 0.01 / m.stat.extent; mg = m.geom('mover_geom').id
d = mujoco.MjData(m); r = mujoco.Renderer(m, height=R.H, width=R.W); r.enable_segmentation_rendering()
T = np.load(f'{N}/t34/truth/{tag}.truth19.npz')['sim_t']; st, a, b, c = R.reads(tag); mt, mx, my, myaw = R.mover_track(tag)
G = int(mujoco.mjtObj.mjOBJ_GEOM)
for i in fr:
    tt = T[i] + R.OFF_DEF; q = b(tt); q /= np.linalg.norm(q); d.qpos[:3] = a(tt); d.qpos[3:7] = q; d.qpos[7:21] = c(tt)
    x, y, yw = np.interp(T[i], mt, mx), np.interp(T[i], mt, my), np.interp(T[i], mt, myaw)
    d.mocap_pos[0] = [x, y, 0.0]; d.mocap_quat[0] = [np.cos(yw / 2), 0, 0, np.sin(yw / 2)]
    mujoco.mj_forward(m, d); out = []
    for zn in (zdef, z1):
        m.vis.map.znear = zn; s = R.seg_render(r, d, cid); out.append(np.where(s[:, :, 1] == G, s[:, :, 0], -1).astype(np.int16))
    np.savez_compressed(f'{N}/t53/rend/{tag}/g{i:06d}.npz', gd=out[0], g1=out[1], mg=mg)
print(f'DONE {tag} {len(fr)} frames retries {R.NRETRY[0]}', flush=True)
