"""t56/r56.py TAG FRAMES_TXT OUT_NPZ (TWIN python, MuJoCo 3.10, no cv2): TRUE depth + visibility for the T56 flow-error measurement.
Same renderer as t54/rend54 (seg44/render44 scene + mover, truth state at T + OFF_DEF, znear 1 cm, portrait 360x640 -> half res 180x320
by 2x2 mean of INVERSE depth; mover mask = any of 2x2). For every reference frame r of FRAMES_TXT also renders the frames k = r +- L
(L in ref46 LAGS) and stores, per signed lag, where each half-res px of r lands at k under the TRUE pose (pose45 Rt/Ct, cv axes, KH):
  occ  = landing point hidden at k (rendered inv depth at k > predicted inv depth x 1.10 + 0.02, nearest sample) or out of frame / no pose
  onmv = landing point covered by the mover at k
Output: frames, lags (signed, fixed order), inv (r, H, W) float16 1/m, mover (packed), occ/onmv (r, nlag, packed), kok (r, nlag)."""
import sys, json, time, numpy as np, mujoco
N = '/Users/samsung-pc/MicroduckLab/nav_work/nav'; sys.path[:0] = [f'{N}/seg44']
import render44 as R
LAGS = [1, 2, 3, 4, 6, 8, 11, 16, 22, 30]; SL = sorted([-L for L in LAGS] + LAGS)
W, H = 180, 320
KF = np.array([[434.55844123, 0, 179.5], [0, 434.55844123, 319.5], [0, 0, 1]])
KH = KF.copy(); KH[:2] /= 2; KH[0, 2] = (179.5 + 0.5) / 2 - 0.5; KH[1, 2] = (319.5 + 0.5) / 2 - 0.5
KI = np.linalg.inv(KH)
XX, YY = np.meshgrid(np.arange(W, dtype=np.float64), np.arange(H, dtype=np.float64))
RAY = np.stack([XX, YY, np.ones_like(XX)], -1) @ KI.T          # (H, W, 3), z = 1

tag, ftxt, out = sys.argv[1], sys.argv[2], sys.argv[3]
fr = np.array(sorted(set(int(x) for x in open(ftxt).read().split())), int)
seed = int(tag.split('_s')[-1]); mv = json.load(open(f'{N}/t34/mover_l_s{seed}.json'))
m, cid = R.build(mv); m.vis.map.znear = 0.01 / m.stat.extent
d = mujoco.MjData(m); rr = mujoco.Renderer(m, height=R.H, width=R.W); mg = m.geom('mover_geom').id
T = np.load(f'{N}/t34/truth/{tag}.truth19.npz')['sim_t']
Z = np.load(f'{N}/diag45/out/{tag}.pose45.npz'); Rt, Ct = Z['Rt'], Z['Ct']; nT = len(Z['sim_t'])
st, a, b, c = R.reads(tag); mt, mx, my, myaw = R.mover_track(tag)
CACHE = {}


def render(i):
    if i in CACHE: return CACHE[i]
    tt = T[i] + R.OFF_DEF
    if not (0 <= i < min(len(T), nT)) or not (st[0] <= tt <= st[-1]):
        CACHE[i] = None; return None
    q = b(tt); q /= np.linalg.norm(q); d.qpos[:3] = a(tt); d.qpos[3:7] = q; d.qpos[7:21] = c(tt)
    x, y, yw = np.interp(T[i], mt, mx), np.interp(T[i], mt, my), np.interp(T[i], mt, myaw)
    d.mocap_pos[0] = [x, y, 0.0]; d.mocap_quat[0] = [np.cos(yw / 2), 0, 0, np.sin(yw / 2)]
    mujoco.mj_forward(m, d)
    rr.disable_segmentation_rendering(); rr.enable_depth_rendering(); rr.update_scene(d, camera=cid); dep = rr.render().copy()
    rr.disable_depth_rendering(); sg = R.seg_render(rr, d, cid)
    dep = np.rot90(dep, R.ROT); mk = np.rot90((sg[..., 0] == mg) & (sg[..., 1] == mujoco.mjtObj.mjOBJ_GEOM), R.ROT)
    inv = (1.0 / np.maximum(dep, 1e-3)).reshape(H, 2, W, 2).mean((1, 3)).astype(np.float32)
    mb = mk.reshape(H, 2, W, 2).any((1, 3))
    CACHE[i] = (inv, mb)
    if len(CACHE) > 160: CACHE.pop(next(iter(CACHE)))
    return CACHE[i]


n = len(fr); nl = len(SL)
INV = np.full((n, H, W), np.nan, np.float16); MV = np.zeros((n, H, W), bool)
PW = (W + 7) // 8; OCC = np.full((n, nl, H, PW), 255, np.uint8); ONM = np.zeros((n, nl, H, PW), np.uint8); KOK = np.zeros((n, nl), bool); t0 = time.time()
for j, r in enumerate(fr):
    A = render(r)
    if A is None: continue
    inv, mb = A; INV[j] = inv.astype(np.float16); MV[j] = mb
    Xr = RAY / np.maximum(inv, 1e-3)[..., None]
    for li, L in enumerate(SL):
        k = r + L; B = render(k) if 0 <= k < nT else None
        if B is None: continue
        KOK[j, li] = True; invk, mbk = B
        Rk = Rt[k].T @ Rt[r]; tk = Rt[k].T @ (Ct[r] - Ct[k])
        Xk = Xr @ Rk.T + tk; zk = Xk[..., 2]
        with np.errstate(divide='ignore', invalid='ignore'):
            u = KH[0, 0] * Xk[..., 0] / zk + KH[0, 2]; v = KH[1, 1] * Xk[..., 1] / zk + KH[1, 2]
        ui = np.rint(u); vi = np.rint(v)
        inf = (zk > 0.01) & (ui >= 0) & (ui <= W - 1) & (vi >= 0) & (vi <= H - 1) & np.isfinite(u) & np.isfinite(v)
        uu = np.where(inf, ui, 0).astype(int); vv = np.where(inf, vi, 0).astype(int)
        pk = 1.0 / np.maximum(zk, 0.01)
        hid = invk[vv, uu] > pk * 1.10 + 0.02
        OCC[j, li] = np.packbits(~inf | hid, axis=-1); ONM[j, li] = np.packbits(inf & mbk[vv, uu], axis=-1)
    if j % 50 == 0: print(f'{tag} {j}/{n} {time.time() - t0:.0f}s', flush=True)
np.savez_compressed(out + '.tmp.npz', frames=fr, lags=np.array(SL), inv=INV, mover=np.packbits(MV, axis=-1),
                    occ=OCC, onmv=ONM, kok=KOK)
import os; os.replace(out + '.tmp.npz', out)
print(f'DONE {tag} {n} frames {time.time() - t0:.0f}s -> {out}', flush=True)
