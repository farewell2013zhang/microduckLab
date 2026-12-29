"""t59/seg59fix.py = t58/seg58.py with inputs t59/seg and output t59/seg_fix (run through t59/r59.py for cylinder/ellipsoid movers). Original doc: t58/seg58.py TAG [TAG ..]: fixed seg44 truth (T58 step 1) -> t58/seg_fix/TAG.seg44.npz (same format as t53/seg; t53/seg and t54rec/seg are
only read). Frames whose render time lies inside a truth-read gap that fill58 filled with h states are re-rendered with the filled pose
(render44 scene, mover, ZNEAR, OFF as the stored file); every other frame keeps its stored mask bits. Also writes per-frame outline-edge
scores (tt57: mean Lab gradient on the mask outline, full res) of stored vs fixed masks for the changed frames -> logs/seg58_TAG.jsonl."""
import os, sys, json
os.environ.setdefault('OMP_NUM_THREADS', '1')
sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/seg44'); sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/t58')
import numpy as np, cv2, mujoco
import render44 as R, fill58 as F
N = '/Users/samsung-pc/MicroduckLab/nav_work/nav'; D = f'{N}/t59'
class _Src(dict):
    def __missing__(self, t): return f'{N}/t59/seg/{t}.seg44.npz'
SRC = _Src()


def grad(im):
    lab = cv2.cvtColor(cv2.GaussianBlur(im, (3, 3), 0), cv2.COLOR_BGR2LAB).astype(np.float32); g = 0
    for c in range(3): g = g + cv2.Sobel(lab[..., c], cv2.CV_32F, 1, 0) ** 2 + cv2.Sobel(lab[..., c], cv2.CV_32F, 0, 1) ** 2
    return np.sqrt(g)
def outline(mk):
    m = mk.astype(np.uint8); return (cv2.dilate(m, np.ones((3, 3), np.uint8)) - cv2.erode(m, np.ones((3, 3), np.uint8))) > 0


def main(tag):
    S = dict(np.load(SRC[tag])); off = float(S['off_ms']) / 1e3; n = len(S['npx'])
    if abs(off * 1e3 + 6) > 1e-6: print('WARN off', off)
    seed = int(tag.split('_s')[-1]); mv = json.load(open(f'{N}/t34/mover_l_s{seed}.json'))
    os.environ['SEG44_ZNEAR_M'] = '0.01'; R.ZN = 0.01   # t53/seg = t53/truth53.py (1 cm near plane); verified below on unchanged frames
    m, cid = R.build(mv); R.FOVY = float(m.cam_fovy[cid]); d = mujoco.MjData(m); mg = m.geom('mover_geom').id
    Z = np.load(f'{N}/t34/truth/{tag}.truth19.npz'); T = Z['sim_t']; assert len(T) == n
    T2, Str, Squ, Sjt, info = F.pose_fn(tag); st = info['st_reads']
    st0, Str0, Squ0, Sjt0 = R.reads(tag); mt, mx, my, myaw = R.mover_track(tag)
    rr = mujoco.Renderer(m, height=R.H, width=R.W); rr.enable_segmentation_rendering()
    added = np.setdiff1d(T2, st)
    def render(i, Sp):
        Str_, Squ_, Sjt_, s0 = Sp; t = np.clip(T[i] + off, s0[0], s0[-1])
        q = Squ_(t); q /= np.linalg.norm(q); d.qpos[:3] = Str_(t); d.qpos[3:7] = q; d.qpos[7:21] = Sjt_(t)
        x, y, yw = np.interp(T[i], mt, mx), np.interp(T[i], mt, my), np.interp(T[i], mt, myaw)
        d.mocap_pos[0] = [x, y, 0.0]; d.mocap_quat[0] = [np.cos(yw / 2), 0, 0, np.sin(yw / 2)]
        mujoco.mj_kinematics(m, d); mujoco.mj_camlight(m, d)
        C = d.cam_xpos[cid].copy(); Rc = d.cam_xmat[cid].reshape(3, 3).copy()
        bb, fr = R.proj_bbox(R.corners(x, y, yw, mv['size']), C, Rc)
        if bb is None or bb[2] < -2 or bb[0] > 361 or bb[3] < -2 or bb[1] > 641: return np.zeros((640, 360), bool)
        sg = R.seg_render(rr, d, cid); seg = np.rot90(sg[:, :, 0], R.ROT); typ = np.rot90(sg[:, :, 1], R.ROT)
        return (seg == mg) & (typ == int(mujoco.mjtObj.mjOBJ_GEOM))
    # znear / setup check: re-render 30 unchanged visible frames with the ORIGINAL splines -> must equal the stored masks
    vis = np.nonzero(S['npx'] > 200)[0]; chk = vis[:: max(1, len(vis) // 30)][:30]; bad = 0
    for i in chk: bad += int((render(i, (Str0, Squ0, Sjt0, st0)) != R.mask_of(S, i)).sum() > 0)
    print(tag, 'setup check: frames differing from stored', bad, '/', len(chk), flush=True); assert bad <= 1, 'render setup differs from the stored truth'
    tr = T + off; ii = np.searchsorted(st, tr).clip(1, len(st) - 1)
    lo, hi = st[ii - 1], st[ii]; ka = np.searchsorted(added, lo, side='right'); kb = np.searchsorted(added, hi, side='left')
    chg = np.nonzero((kb > ka) & S['pok'] & (tr > st[0]) & (tr < st[-1]))[0]
    masks = {}; log = open(f'{D}/logs/seg58_{tag}.jsonl', 'w'); nd = 0
    for i in chg:
        mk = render(i, (Str, Squ, Sjt, T2)); masks[i] = mk; old = R.mask_of(S, i)
        if (mk != old).any(): nd += 1
        if S['npx'][i] >= 300 or mk.sum() >= 300:
            im = cv2.imread(f'{N}/t53/runs/{tag}_frames/{i:06d}.jpg'); G = grad(im)
            s_ = lambda k: float(G[outline(k)].mean()) if outline(k).sum() > 50 else None
            iou = float((mk & old).sum() / max(1, (mk | old).sum()))
            log.write(json.dumps(dict(f=int(i), npx_old=int(old.sum()), npx_new=int(mk.sum()), iou=iou, s_old=s_(old), s_new=s_(mk))) + '\n')
    log.close()
    npx = S['npx'].copy(); mb = S['mb'].copy(); crops = {}
    for i in range(n):
        if i in masks:
            mk = masks[i]; c = int(mk.sum()); npx[i] = c; mb[i] = -1
            if c:
                ys, xs = np.nonzero(mk); x0, y0, x1, y1 = xs.min(), ys.min(), xs.max(), ys.max(); mb[i] = (x0, y0, x1, y1)
                crops[i] = np.packbits(mk[y0:y1 + 1, x0:x1 + 1].ravel())
        elif S['npx'][i] > 0: crops[i] = S['bits'][S['off'][i]:S['off'][i + 1]]
    offs = np.zeros(n + 1, np.int64); pos = 0; parts = []
    for i in range(n):
        offs[i] = pos
        if i in crops: parts.append(crops[i]); pos += len(crops[i])
    offs[n] = pos
    out = dict(S); out.update(npx=npx, mb=mb, off=offs, bits=np.concatenate(parts) if parts else np.zeros(0, np.uint8), fixed=np.isin(np.arange(n), chg))
    np.savez_compressed(f'{D}/seg_fix/{tag}.seg44.npz', **out)
    print(tag, 'frames', n, 're-rendered', len(chg), 'mask changed', nd, info, flush=True)


if __name__ == '__main__':
    for t in sys.argv[1:]: main(t)
