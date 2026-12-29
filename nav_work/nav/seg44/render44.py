"""seg44/render44.py TAG [TAG..] [--frames i,j,..] [--off MS]: offline MuJoCo segmentation truth for a twin run (design 055 seg44).

Scene = scene_apartment.xml + the twin mover (mocap box as body_server.build_world; size / rgba from t34/mover_l_sSEED.json).
Per frame i of t34/truth/TAG.truth19.npz (render sim time sim_t = the camera's stamp sim time):
  robot qpos[:21] = cubic spline of the twin truth reads (jsonl 'cs': st, trunk, q, tq[:14], every 60-120 ms) at sim_t + OFF
  mover = linear interpolation of TAG.mover.txt (sim_t x y yaw, 20 ms; yaw unwrapped) at sim_t
  props (obj_/ball_ free bodies) at their start pose (pushed positions are not logged)
  head_camera turned 180 deg about its x axis (as sim/camera.py), 640x360 segmentation, rotated to the 360x640 portrait frame.
Frames whose near-plane-clipped box projection misses the image (+2 px) are skipped (empty mask).
Out seg44/seg/TAG.seg44.npz: sim_t, npx (mask px), mb (n,4 mask bbox x0 y0 x1 y1 incl, -1 none), pb (n,4 projected clipped box bbox,
NaN none), pok (render time inside the truth reads; outside = pose unknown, the robot pose is clamped), front (box centre in front), rend (rendered), off (start offsets into bits), bits (packbits of the bbox crops),
Prints one summary line per tag."""
import sys, os, json, time
os.environ.setdefault('OMP_NUM_THREADS', '1')
import numpy as np, mujoco


class CubicSpline:
    """natural cubic spline (scipy is not in the vision-sim venv), y (n, k), x strictly increasing"""
    def __init__(self, x, y, axis=0):
        x = np.asarray(x, float); y = np.asarray(y, float); n = len(x); h = np.diff(x)
        a = np.zeros(n); b = np.ones(n); c = np.zeros(n); r = np.zeros_like(y)
        a[1:-1] = h[:-1] / 6; b[1:-1] = (h[:-1] + h[1:]) / 3; c[1:-1] = h[1:] / 6
        r[1:-1] = (y[2:] - y[1:-1]) / h[1:, None] - (y[1:-1] - y[:-2]) / h[:-1, None]
        for i in range(1, n):   # Thomas
            w = a[i] / b[i - 1]; b[i] -= w * c[i - 1]; r[i] -= w * r[i - 1]
        M = np.zeros_like(y); M[-1] = r[-1] / b[-1]
        for i in range(n - 2, -1, -1): M[i] = (r[i] - c[i] * M[i + 1]) / b[i]
        self.x, self.y, self.M, self.h = x, y, M, h
    def __call__(self, t):
        x, y, M, h = self.x, self.y, self.M, self.h
        k = int(np.clip(np.searchsorted(x, t) - 1, 0, len(x) - 2)); hk = h[k]; A = (x[k + 1] - t) / hk; B = (t - x[k]) / hk
        return A * y[k] + B * y[k + 1] + ((A ** 3 - A) * M[k] + (B ** 3 - B) * M[k + 1]) * hk * hk / 6
N = '/Users/samsung-pc/MicroduckLab/nav_work/nav'; RUNS = f'{N}/t34/runs'; OUT = f'{N}/seg44/seg'
SCENE = '/Users/samsung-pc/MicroduckLab/repos/microduck_rl/src/mjlab_microduck/robot/microduck/scene_apartment.xml'
W, H = 640, 360
ZN = 0.03
EDGES = [(a, b) for a in range(8) for b in range(a + 1, 8) if bin(a ^ b).count('1') == 1]


def build(mv):
    spec = mujoco.MjSpec.from_file(SCENE)
    lx, ly, lz = mv['size']
    b = spec.worldbody.add_body(name='mover', mocap=True, pos=[mv['x'][0], mv['y'][0], 0.0])
    b.add_geom(name='mover_geom', type=mujoco.mjtGeom.mjGEOM_BOX, size=[lx / 2, ly / 2, lz / 2], pos=[0, 0, lz / 2],
               contype=0, conaffinity=0, rgba=mv.get('rgba', [0.85, 0.45, 0.15, 1.0]))
    m = spec.compile()
    cid = m.camera('head_camera').id
    fixed = np.zeros(4); mujoco.mju_mulQuat(fixed, m.cam_quat[cid], np.array([0.0, 1.0, 0.0, 0.0])); m.cam_quat[cid] = fixed
    # near clip: runs recorded before 2026-12-20 used MuJoCo's default (0.01 x extent = 0.142 m); the twin camera
    # now renders at 1 cm (microduck_rl sim/camera.py). Set SEG44_ZNEAR_M=0.01 when rendering truth for new runs.
    zn = os.environ.get('SEG44_ZNEAR_M')
    if zn: m.vis.map.znear = float(zn) / m.stat.extent
    return m, cid


def reads(tag):
    st, tr, qu, jt = [], [], [], []
    for l in open(f'{RUNS}/{tag}.jsonl'):
        if '"cs"' not in l: continue
        try: c = json.loads(l)['cs']
        except ValueError: continue
        if c.get('st') is None or not c.get('tq'): continue
        st.append(c['st']); tr.append(c['trunk']); qu.append(c['q']); jt.append(c['tq'][:14])
    st, tr, qu, jt = map(np.array, (st, tr, qu, jt))
    o = np.argsort(st, kind='stable'); st, tr, qu, jt = st[o], tr[o], qu[o], jt[o]
    for i in range(1, len(qu)):
        if qu[i] @ qu[i - 1] < 0: qu[i] = -qu[i]
    u, k = np.unique(st, return_index=True)
    return u, CubicSpline(u, tr[k], axis=0), CubicSpline(u, qu[k], axis=0), CubicSpline(u, jt[k], axis=0)


def mover_track(tag):
    M = np.loadtxt(f'{RUNS}/{tag}.mover.txt', ndmin=2); o = np.argsort(M[:, 0], kind='stable'); M = M[o]
    u, k = np.unique(M[:, 0], return_index=True); M = M[k]
    return M[:, 0], M[:, 1], M[:, 2], np.unwrap(M[:, 3])


def corners(mx, my, yaw, size):
    lx, ly, lz = size; c, s = np.cos(yaw), np.sin(yaw)
    return np.array([[mx + c * a - s * b, my + s * a + c * b, z] for a in (-lx / 2, lx / 2) for b in (-ly / 2, ly / 2) for z in (0.0, lz)])


def proj_bbox(P, C, Rc):
    """P world corners, camera C, Rc = MuJoCo cam xmat (cols x right, y up, -z forward in the 640x360 render).
    Returns bbox in the PORTRAIT frame (x0, y0, x1, y1) of the near-plane clipped box, or None; front flag of the centre."""
    d = (P - C) @ Rc; z = -d[:, 2]
    pts = [d[j] for j in range(8) if z[j] >= ZN]
    for a, b in EDGES:
        if (z[a] >= ZN) != (z[b] >= ZN):
            s = (ZN - z[a]) / (z[b] - z[a]); pts.append(d[a] + s * (d[b] - d[a]))
    front = z.mean() > 0
    if not pts: return None, front
    Q = np.array(pts); zz = -Q[:, 2]
    f = 0.5 * H / np.tan(np.radians(FOVY) / 2)
    xr = (W - 1) / 2 + f * Q[:, 0] / zz; yr = (H - 1) / 2 - f * Q[:, 1] / zz   # render (landscape) pixels
    u, v = to_portrait(xr, yr)
    return (u.min(), v.min(), u.max(), v.max()), front


# portrait mapping (set by ROT, found on saved frames): render pixel (xr, yr) in 640x360 -> portrait (u, v) in 360x640
ROT = int(os.environ.get('SEG_ROT', '3'))   # k of np.rot90(render, k)


def to_portrait(xr, yr):
    if ROT == 1: return yr, (W - 1) - xr           # rot90 counter-clockwise: new[r, c] = old[c, W-1-r]
    if ROT == 3: return (H - 1) - yr, xr
    raise ValueError(ROT)


FOVY = 45.0
NRETRY = [0]


def seg_render(r, d, cid):
    """segmentation render (H, W, 2) with retries: rarely the read-back is a colour image (ids out of range -> IndexError in mujoco)"""
    for k in range(5):
        r.enable_segmentation_rendering(); r.update_scene(d, camera=cid)
        try: return r.render()
        except IndexError: NRETRY[0] += 1
    raise RuntimeError('segmentation render failed 5 times')


OFF_DEF = float(os.environ.get('SEG_OFF_MS', '-6')) / 1e3   # align44: the render shows the pose ~6 ms before its stamp sim time


def main(tag, frames=None, off=OFF_DEF, keep_full=False):
    global FOVY
    seed = int(tag.split('_s')[-1])
    mv = json.load(open(f'{N}/t34/mover_l_s{seed}.json'))
    m, cid = build(mv); FOVY = float(m.cam_fovy[cid]); d = mujoco.MjData(m)
    mg = m.geom('mover_geom').id
    Z = np.load(f'{N}/t34/truth/{tag}.truth19.npz'); T = Z['sim_t']; n = len(T)
    st, Str, Squ, Sjt = reads(tag); mt, mx, my, myaw = mover_track(tag)
    r = mujoco.Renderer(m, height=H, width=W); r.enable_segmentation_rendering()
    idx = range(n) if frames is None else frames
    npx = np.zeros(n, np.int32); mb = np.full((n, 4), -1, np.int32); pb = np.full((n, 4), np.nan, np.float32)
    front = np.zeros(n, bool); rend = np.zeros(n, bool); crops = {}; full = {}
    t0 = time.time()
    for i in idx:
        t = T[i] + off
        q = Squ(np.clip(t, st[0], st[-1])); q /= np.linalg.norm(q)
        d.qpos[:3] = Str(np.clip(t, st[0], st[-1])); d.qpos[3:7] = q; d.qpos[7:21] = Sjt(np.clip(t, st[0], st[-1]))
        x, y, yw = np.interp(T[i], mt, mx), np.interp(T[i], mt, my), np.interp(T[i], mt, myaw)
        d.mocap_pos[0] = [x, y, 0.0]; d.mocap_quat[0] = [np.cos(yw / 2), 0, 0, np.sin(yw / 2)]
        mujoco.mj_kinematics(m, d); mujoco.mj_camlight(m, d)
        C = d.cam_xpos[cid].copy(); Rc = d.cam_xmat[cid].reshape(3, 3).copy()
        bb, fr = proj_bbox(corners(x, y, yw, mv['size']), C, Rc); front[i] = fr
        if bb is None: continue
        pb[i] = np.clip(bb, -2000, 2000)
        if bb[2] < -2 or bb[0] > 361 or bb[3] < -2 or bb[1] > 641: continue
        sg = seg_render(r, d, cid)
        seg = np.rot90(sg[:, :, 0], ROT); typ = np.rot90(sg[:, :, 1], ROT)
        rend[i] = True
        mk = (seg == mg) & (typ == int(mujoco.mjtObj.mjOBJ_GEOM))
        if keep_full: full[i] = np.where(typ == int(mujoco.mjtObj.mjOBJ_GEOM), seg, -1)
        c = int(mk.sum()); npx[i] = c
        if c:
            ys, xs = np.nonzero(mk); x0, y0, x1, y1 = xs.min(), ys.min(), xs.max(), ys.max()
            mb[i] = (x0, y0, x1, y1); crops[i] = np.packbits(mk[y0:y1 + 1, x0:x1 + 1].ravel())
    offs = np.full(n + 1, 0, np.int64); parts = []
    pos = 0
    for i in range(n):
        offs[i] = pos
        if i in crops: parts.append(crops[i]); pos += len(crops[i])
    offs[n] = pos
    bits = np.concatenate(parts) if parts else np.zeros(0, np.uint8)
    if frames is None:
        pok = (T + off >= st[0]) & (T + off <= st[-1])
        np.savez_compressed(f'{OUT}/{tag}.seg44.npz', sim_t=T, pok=pok, off_ms=off * 1e3, npx=npx, mb=mb, pb=pb, front=front, rend=rend, off=offs, bits=bits)
    print(f'{tag} n {n} retries {NRETRY[0]} rendered {int(rend.sum())} vis40 {int((npx >= 40).sum())} {time.time() - t0:.0f}s', flush=True)
    return dict(npx=npx, mb=mb, pb=pb, front=front, rend=rend, off=offs, bits=bits, full=full, mg=mg)


def mask_of(S, i, shape=(640, 360)):
    """full-res bool mask of frame i from a seg44 npz dict"""
    m = np.zeros(shape, bool)
    if S['npx'][i] <= 0: return m
    x0, y0, x1, y1 = S['mb'][i]; h, w = y1 - y0 + 1, x1 - x0 + 1
    b = np.unpackbits(S['bits'][S['off'][i]:S['off'][i + 1]])[:h * w].reshape(h, w).astype(bool)
    m[y0:y1 + 1, x0:x1 + 1] = b
    return m


if __name__ == '__main__':
    a = sys.argv[1:]; fr = None; off = OFF_DEF
    if '--frames' in a: k = a.index('--frames'); fr = [int(x) for x in a[k + 1].split(',')]; del a[k:k + 2]
    if '--off' in a: k = a.index('--off'); off = float(a[k + 1]) / 1e3; del a[k:k + 2]
    for t in a: main(t, fr, off)
