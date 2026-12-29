"""t53/rend53.py TAG OUT.npz ZN_M|def i,j,..|a-b : RGB re-render of twin frames from logged truth poses, run with the TWIN's own python
(microduck_rl/.venv, MuJoCo 3.10.0 as recorded; vision-sim venv has 3.17.0 which renders differently). No cv2 here: writes the raw
UYVY (H, 2W) per frame as the twin camera sends it (sim/camera.py to_uyvy); decode with cv2 COLOR_YUV2BGR_UYVY + rot90(ROT) elsewhere.
Pose = render44 (truth reads spline at sim_t - 6 ms, mover interp, free props at start pose)."""
import sys, os, json, numpy as np, mujoco
N = '/Users/samsung-pc/MicroduckLab/nav_work/nav'; sys.path.insert(0, f'{N}/seg44')
import render44 as R
_Y = np.array([0.299, 0.587, 0.114]); _U = np.array([-0.168736, -0.331264, 0.5]); _V = np.array([0.5, -0.418688, -0.081312])


def to_uyvy(rgb):
    f = rgb.astype(np.float32); y = f @ _Y; u = f @ _U + 128; v = f @ _V + 128; p = f.shape[1] // 2
    k = np.empty((f.shape[0], p, 4), np.uint8)
    k[..., 0] = np.clip((u[:, 0::2] + u[:, 1::2]) / 2, 0, 255); k[..., 1] = np.clip(y[:, 0::2], 0, 255)
    k[..., 2] = np.clip((v[:, 0::2] + v[:, 1::2]) / 2, 0, 255); k[..., 3] = np.clip(y[:, 1::2], 0, 255)
    return k.reshape(f.shape[0], f.shape[1] * 2)


def frames_arg(s):
    out = []
    for p in s.split(','):
        if '-' in p: a, b = map(int, p.split('-')); out += range(a, b + 1)
        else: out.append(int(p))
    return out


if __name__ == '__main__':
    tag, out, zn, fr = sys.argv[1], sys.argv[2], sys.argv[3], frames_arg(sys.argv[4])
    seed = int(tag.split('_s')[-1]); mv = json.load(open(f'{N}/t34/mover_l_s{seed}.json'))
    m, cid = R.build(mv)
    if zn != 'def': m.vis.map.znear = float(zn) / m.stat.extent
    d = mujoco.MjData(m); r = mujoco.Renderer(m, height=R.H, width=R.W)
    T = np.load(f'{N}/t34/truth/{tag}.truth19.npz')['sim_t']
    st, a, b, c = R.reads(tag); mt, mx, my, myaw = R.mover_track(tag)
    U = np.zeros((len(fr), R.H, 2 * R.W), np.uint8); pok = np.zeros(len(fr), bool)
    for k, i in enumerate(fr):
        t0 = T[i] + R.OFF_DEF; pok[k] = st[0] <= t0 <= st[-1]; t = np.clip(t0, st[0], st[-1])
        q = b(t); q /= np.linalg.norm(q); d.qpos[:3] = a(t); d.qpos[3:7] = q; d.qpos[7:21] = c(t)
        x, y, yw = np.interp(T[i], mt, mx), np.interp(T[i], mt, my), np.interp(T[i], mt, myaw)
        d.mocap_pos[0] = [x, y, 0.0]; d.mocap_quat[0] = [np.cos(yw / 2), 0, 0, np.sin(yw / 2)]
        mujoco.mj_forward(m, d); r.update_scene(d, camera=cid); U[k] = to_uyvy(r.render())
    np.savez_compressed(out, frames=np.array(fr), uyvy=U, pok=pok, znear_m=float(m.vis.map.znear * m.stat.extent), mujoco=mujoco.__version__)
    print(f'{tag} {len(fr)} frames znear {m.vis.map.znear * m.stat.extent:.4f} m mujoco {mujoco.__version__} -> {out}', flush=True)
