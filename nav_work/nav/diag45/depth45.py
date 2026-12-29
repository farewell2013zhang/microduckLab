"""diag45/depth45.py TAG: MuJoCo depth (m, optical axis) at every case start / label frame of out/TAG.cases45.json, true pose
(render44 scene + mover). One renderer per process (render44 note). Out out/TAG.depth45.npz: idx (frames), dep (k, 160, 90) float16
portrait (downscaled 4x)."""
import sys, os, json
os.environ.setdefault('OMP_NUM_THREADS', '1')
import numpy as np, mujoco, cv2
N = '/Users/samsung-pc/MicroduckLab/nav_work/nav'; sys.path.insert(0, f'{N}/seg44')
import render44 as R4
tag = sys.argv[1]; seed = int(tag.split('_s')[-1])
mv = json.load(open(f'{N}/t34/mover_l_s{seed}.json')); m, cid = R4.build(mv); d = mujoco.MjData(m)
T = np.load(f'{N}/t34/truth/{tag}.truth19.npz')['sim_t']
st, Str, Squ, Sjt = R4.reads(tag); mt, mx, my, myaw = R4.mover_track(tag)
C = json.load(open(f'{N}/diag45/out/{tag}.cases45.json'))['cases']
idx = sorted({c['i0'] for c in C} | {c.get('ilab', c['i0']) for c in C} | {c.get('i1', c['i0']) for c in C})
r = mujoco.Renderer(m, height=360, width=640); r.enable_depth_rendering()
out = []
for i in idx:
    t = float(np.clip(T[i] - 0.006, st[0], st[-1])); q = Squ(t); q /= np.linalg.norm(q)
    d.qpos[:3] = Str(t); d.qpos[3:7] = q; d.qpos[7:21] = Sjt(t)
    x, y, yw = np.interp(T[i], mt, mx), np.interp(T[i], mt, my), np.interp(T[i], mt, myaw)
    d.mocap_pos[0] = [x, y, 0.0]; d.mocap_quat[0] = [np.cos(yw / 2), 0, 0, np.sin(yw / 2)]
    mujoco.mj_kinematics(m, d); mujoco.mj_camlight(m, d)
    r.update_scene(d, camera=cid); dep = np.rot90(r.render(), 3)
    out.append(cv2.resize(np.ascontiguousarray(dep, np.float32), (90, 160), interpolation=cv2.INTER_NEAREST).astype(np.float16))
np.savez_compressed(f'{N}/diag45/out/{tag}.depth45.npz', idx=np.array(idx), dep=np.array(out))
print(tag, 'depth frames', len(idx), 'median depth', float(np.median(np.array(out, np.float32))), flush=True)
