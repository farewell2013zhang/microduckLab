"""t53/cmp53.py TAG [K]: step 1a - re-render UNCLIPPED twin frames (RGB) from logged truth poses, compare with the recorded jpg.
Render as the twin: head_camera turned 180 deg about x, 640x360 RGB -> UYVY (sim/camera.py to_uyvy) -> BGR -> rot90 (render44.ROT).
Two variants per frame: default znear (as recorded) and znear 1 cm. Offsets per render44 (pose -6 ms).
Per frame: mean abs diff (grey), % px |d|>25, phase-correlation shift, and the same after the best integer shift (<=3 px).
Draws original | re-render | |diff|x4 for worst + some sampled frames."""
import sys, os, json, numpy as np, cv2, mujoco
N = '/Users/samsung-pc/MicroduckLab/nav_work/nav'; sys.path[:0] = [f'{N}/seg44', f'{N}/t7', f'{N}/g7', f'{N}/t52']
import render44 as R
from load import load
import clip52
sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/repos/microduck_rl/src/mjlab_microduck/sim')
_Y = np.array([0.299, 0.587, 0.114]); _U = np.array([-0.168736, -0.331264, 0.5]); _V = np.array([0.5, -0.418688, -0.081312])


def to_uyvy(rgb):
    f = rgb.astype(np.float32); y = f @ _Y; u = f @ _U + 128; v = f @ _V + 128; p = f.shape[1] // 2
    k = np.empty((f.shape[0], p, 4), np.uint8)
    k[..., 0] = np.clip((u[:, 0::2] + u[:, 1::2]) / 2, 0, 255); k[..., 1] = np.clip(y[:, 0::2], 0, 255)
    k[..., 2] = np.clip((v[:, 0::2] + v[:, 1::2]) / 2, 0, 255); k[..., 3] = np.clip(y[:, 1::2], 0, 255)
    return k.reshape(f.shape[0], f.shape[1] * 2)


def setup(tag):
    seed = int(tag.split('_s')[-1]); mv = json.load(open(f'{N}/t34/mover_l_s{seed}.json'))
    m, cid = R.build(mv); d = mujoco.MjData(m); r = mujoco.Renderer(m, height=R.H, width=R.W)
    st, a, b, c = R.reads(tag); mt, mx, my, myaw = R.mover_track(tag)
    zdef = float(m.vis.map.znear)
    def render(T, i, zn_m=None, off=R.OFF_DEF):
        m.vis.map.znear = zdef if zn_m is None else zn_m / m.stat.extent
        t = np.clip(T[i] + off, st[0], st[-1]); q = b(t); q /= np.linalg.norm(q)
        d.qpos[:3] = a(t); d.qpos[3:7] = q; d.qpos[7:21] = c(t)
        x, y, yw = np.interp(T[i], mt, mx), np.interp(T[i], mt, my), np.interp(T[i], mt, myaw)
        d.mocap_pos[0] = [x, y, 0.0]; d.mocap_quat[0] = [np.cos(yw / 2), 0, 0, np.sin(yw / 2)]
        mujoco.mj_forward(m, d); r.update_scene(d, camera=cid); rgb = r.render()
        bgr = cv2.cvtColor(to_uyvy(rgb).reshape(R.H, R.W, 2), cv2.COLOR_YUV2BGR_UYVY)
        return np.ascontiguousarray(np.rot90(bgr, R.ROT))
    return render, st, m


def stats(a, b):
    ga = cv2.cvtColor(a, cv2.COLOR_BGR2GRAY).astype(np.float32); gb = cv2.cvtColor(b, cv2.COLOR_BGR2GRAY).astype(np.float32)
    dd = np.abs(a.astype(np.int16) - b.astype(np.int16)).max(2)
    win = cv2.createHanningWindow(ga.shape[::-1], cv2.CV_32F); (sx, sy), resp = cv2.phaseCorrelate(ga.copy(), gb.copy(), win)
    best = None
    for dy in range(-3, 4):
        for dx in range(-3, 4):
            s = np.abs(ga[8:-8, 8:-8] - np.roll(np.roll(gb, dy, 0), dx, 1)[8:-8, 8:-8]).mean()
            if best is None or s < best[0]: best = (s, dx, dy)
    return dict(mad=float(dd.mean()), p25=float((dd > 25).mean() * 100), sx=round(float(sx), 2), sy=round(float(sy), 2),
                resp=round(float(resp), 3), mad_sh=round(float(best[0]), 2), bdx=int(best[1]), bdy=int(best[2])), dd


def decode(U):
    return [np.ascontiguousarray(np.rot90(cv2.cvtColor(u.reshape(R.H, R.W, 2), cv2.COLOR_YUV2BGR_UYVY), R.ROT)) for u in U]


def twin_render(tag, fr, zn, out):
    import subprocess
    subprocess.run([TWINPY, f'{N}/t53/rend53.py', tag, out, zn, ','.join(map(str, fr))], check=True,
                   env=dict(os.environ, OMP_NUM_THREADS='1', MUJOCO_NUM_THREADS='1'))
    return np.load(out)


TWINPY = '/Users/samsung-pc/MicroduckLab/repos/microduck_rl/.venv/bin/python'
if __name__ == '__main__':
    tag = sys.argv[1]; K = int(sys.argv[2]) if len(sys.argv) > 2 else 40
    D = load(tag, R.RUNS); F = D['F']; Z = np.load(f'{N}/t34/truth/{tag}.truth19.npz'); T = Z['sim_t']
    st = R.reads(tag)[0]
    ok = np.nonzero((T + R.OFF_DEF > st[0]) & (T + R.OFF_DEF < st[-1]))[0]
    ok = np.array([i for i in ok if not any(a - 8 <= i <= b + 8 for a, b in clip52.EV.get(tag, []))])
    rng = np.random.default_rng(53); sel = sorted(rng.choice(ok, min(K, len(ok)), replace=False).tolist())
    so = set(ok.tolist()); near = sorted({i for a, b in clip52.EV.get(tag, []) for i in (a - 9, a - 10, b + 9, b + 10) if i in so})
    fr = sel + near
    A = decode(twin_render(tag, fr, 'def', f'{N}/t53/rend/cmp_{tag}_def.npz')['uyvy'])
    B = decode(twin_render(tag, fr, '0.01', f'{N}/t53/rend/cmp_{tag}_1cm.npz')['uyvy'])
    rows = []
    for k, i in enumerate(fr):
        o = cv2.imread(F['path'][i]); s0, dd = stats(o, A[k]); s1, _ = stats(o, B[k])
        z = float(np.abs(A[k].astype(int) - B[k].astype(int)).max(2).mean())
        bl = float(np.abs(cv2.blur(o, (5, 5)).astype(int) - cv2.blur(A[k], (5, 5)).astype(int)).max(2).mean())
        row = dict(i=int(i), near=bool(i in near), **s0, mad_blur5=round(bl, 2), mad_1cm=round(s1['mad'], 2), zn_vs_1cm=round(z, 3)); rows.append(row)
        print(json.dumps(row), flush=True)
        cv2.imwrite(f'{N}/t53/draw/cmp_{tag}_f{i}.jpg', np.hstack([o, A[k], cv2.applyColorMap(np.clip(dd * 4, 0, 255).astype(np.uint8), cv2.COLORMAP_INFERNO)]),
                    [cv2.IMWRITE_JPEG_QUALITY, 85])
    a = lambda k: np.array([r[k] for r in rows])
    sh = np.hypot(a('sx'), a('sy'))
    print(f'SUMMARY {tag} n {len(rows)} mad median {np.median(a("mad")):.2f} p90 {np.percentile(a("mad"), 90):.2f} | blur5 median {np.median(a("mad_blur5")):.2f} p90 {np.percentile(a("mad_blur5"), 90):.2f}'
          f' | %px>25 median {np.median(a("p25")):.2f} p90 {np.percentile(a("p25"), 90):.2f} | shift median {np.median(sh):.2f} p90 {np.percentile(sh, 90):.2f}'
          f' | default vs 1cm render diff max {a("zn_vs_1cm").max():.3f} (frames >0: {int((a("zn_vs_1cm") > 0).sum())})')
