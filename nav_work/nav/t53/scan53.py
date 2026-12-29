"""t53/scan53.py TAG [a-b]: (twin python, MuJoCo 3.10.0) render every frame with a known pose (pok) twice, znear default (0.142 m, as
recorded) and 1 cm; pixels that differ = what the old near plane clipped away. Writes rend/TAG/fNNNNNN.npz (both renders as UYVY + diff
mask) for frames with >= MINPX differing pixels, and rend/TAG.scan53.npz (per frame: npx differing, pok)."""
import sys, os, json, time, numpy as np, mujoco
N = '/Users/samsung-pc/MicroduckLab/nav_work/nav'; sys.path[:0] = [f'{N}/seg44', f'{N}/t53']
import render44 as R
from rend53 import to_uyvy
MINPX = int(os.environ.get('MINPX', '1'))
tag = sys.argv[1]
seed = int(tag.split('_s')[-1]); mv = json.load(open(f'{N}/t34/mover_l_s{seed}.json'))
m, cid = R.build(mv); zdef = float(m.vis.map.znear); z1 = 0.01 / m.stat.extent
d = mujoco.MjData(m); r = mujoco.Renderer(m, height=R.H, width=R.W)
T = np.load(f'{N}/t34/truth/{tag}.truth19.npz')['sim_t']; n = len(T)
st, a, b, c = R.reads(tag); mt, mx, my, myaw = R.mover_track(tag)
lo, hi = (0, n - 1) if len(sys.argv) < 3 else map(int, sys.argv[2].split('-'))
os.makedirs(f'{N}/t53/rend/{tag}', exist_ok=True)
npx = np.full(n, -1, np.int32); pok = np.zeros(n, bool); t0 = time.time()
for i in range(lo, hi + 1):
    tt = T[i] + R.OFF_DEF; pok[i] = st[0] <= tt <= st[-1]
    if not pok[i]: continue
    q = b(tt); q /= np.linalg.norm(q); d.qpos[:3] = a(tt); d.qpos[3:7] = q; d.qpos[7:21] = c(tt)
    x, y, yw = np.interp(T[i], mt, mx), np.interp(T[i], mt, my), np.interp(T[i], mt, myaw)
    d.mocap_pos[0] = [x, y, 0.0]; d.mocap_quat[0] = [np.cos(yw / 2), 0, 0, np.sin(yw / 2)]
    mujoco.mj_forward(m, d)
    m.vis.map.znear = zdef; r.update_scene(d, camera=cid); A = r.render().copy()
    m.vis.map.znear = z1; r.update_scene(d, camera=cid); B = r.render().copy()
    D = (A != B).any(2); npx[i] = int(D.sum())
    if npx[i] >= MINPX:
        np.savez_compressed(f'{N}/t53/rend/{tag}/f{i:06d}.npz', ud=to_uyvy(A), u1=to_uyvy(B), diff=np.packbits(D))
    if i % 500 == 0: print(f'{tag} {i}/{hi} {time.time() - t0:.0f}s flagged {(npx >= MINPX).sum()}', flush=True)
np.savez(f'{N}/t53/rend/{tag}.scan53.npz', npx=npx, pok=pok, lo=lo, hi=hi)
f = npx >= MINPX
print(f'DONE {tag} frames {hi - lo + 1} pok {pok.sum()} flagged {f.sum()} (>=50px {(npx >= 50).sum()}, >=500px {(npx >= 500).sum()}) {time.time() - t0:.0f}s', flush=True)
