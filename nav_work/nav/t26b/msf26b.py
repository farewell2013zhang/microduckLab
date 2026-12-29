"""t26b/msf26.py: design 055 T26 - image camera-step check with past-mover regions left out (user idea, 2026-12-12).
refine_m(prev, now, rel, stp, normal, height, K, excl, cap, method) -> rel', info
 prev/now: grey float32 net-size pictures (160 x 90); rel/stp: sensors' (IMU/encoder) step X_now = rel X_prev + stp; normal/height:
 floor in the previous camera; excl (bool 160 x 90 or None): regions believed to be movers in earlier frames (previous net mask + tracked
 lock + SHOLD memory, carried by the camera step and dilated) - left out of the fit, so a mover that grows to fill the view cannot pull it.
 method 'pc': phase correlation with a window = Hann x softened keep-mask (weighted mean removed when a mask is present). With excl
   None / empty this is EXACTLY t15/stepfix.refine (same calls, same guards) -> checkable.
 method 'tile': 4 x 3 tiles (40 x 30), per-tile phase correlation on textured, mostly unmasked tiles; robust fit = median shift, inliers
   within TIN px of the median, accepted when >= TMINN inliers and >= TFRAC of the usable tiles agree (else fall back to the sensors).
Fusion with the sensors (both methods): rotation-only correction (dx/fx, -dy/fy) on top of rel, ITERS rounds; a round is accepted only
 when confident (pc: response >= RMIN; tile: inlier test), the round's correction <= cap deg, and the mean abs difference on the
 kept area does not grow. Otherwise the sensors' step is kept (fallback). Mask covering > XMAX of the view -> sensors' step."""
import os, sys, numpy as np, cv2
sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/t15')
import stepfix as SF

ITERS = SF.ITERS; RMIN = SF.RMIN
XMAX = float(os.environ.get('MSF_XMAX', '0.6'))
TIN = float(os.environ.get('MSF_TIN', '1.0')); TMINN = int(os.environ.get('MSF_TMINN', '4')); TFRAC = float(os.environ.get('MSF_TFRAC', '0.6'))
TSTD = float(os.environ.get('MSF_TSTD', '4.0')); TR = float(os.environ.get('MSF_TR', '0.05'))
_win = {}


def _hann(shape):
    if shape not in _win: _win[shape] = cv2.createHanningWindow((shape[1], shape[0]), cv2.CV_32F)
    return _win[shape]


def res_pc(prev, now, rel, stp, normal, height, K, excl):
    if excl is None or not excl.any():
        dx, dy, r, mad = SF.residual(prev, now, rel, stp, normal, height, K)
        return dx, dy, r, mad
    c, v = SF._carry(prev, rel, stp, normal, height, K)
    c = np.where(v, c, now)
    keep = ~excl
    vk = v & keep
    mad = float(np.abs(c - now)[vk].mean()) if vk.any() else np.inf
    w = (_hann(now.shape) * cv2.GaussianBlur(keep.astype(np.float32), (0, 0), 1.5)).astype(np.float32)
    sw = float(w.sum())
    if sw <= 1e-6: return 0.0, 0.0, 0.0, mad
    c2 = (c - float((w * c).sum()) / sw).astype(np.float32); n2 = (now - float((w * now).sum()) / sw).astype(np.float32)
    (dx, dy), r = cv2.phaseCorrelate(c2, n2.copy(), w)
    return dx, dy, r, mad


def res_tile(prev, now, rel, stp, normal, height, K, excl):
    c, v = SF._carry(prev, rel, stp, normal, height, K)
    c = np.where(v, c, now)
    keep = v if excl is None else (v & ~excl)
    mad = float(np.abs(c - now)[keep].mean()) if keep.any() else np.inf
    H, W = now.shape; th, tw = H // 4, W // 3; sh = []
    for a in range(4):
        for b in range(3):
            ys, xs = slice(a * th, (a + 1) * th), slice(b * tw, (b + 1) * tw)
            if keep[ys, xs].mean() < 0.8 or now[ys, xs].std() < TSTD: continue
            ct = np.ascontiguousarray(c[ys, xs]); nt = np.ascontiguousarray(now[ys, xs])
            (dx, dy), r = cv2.phaseCorrelate(ct, nt.copy(), _hann(nt.shape))
            if r >= TR: sh.append((dx, dy))
    if len(sh) < TMINN: return 0.0, 0.0, 0.0, mad
    sh = np.array(sh); md = np.median(sh, 0); inl = np.hypot(*(sh - md).T) <= TIN
    if inl.sum() < TMINN or inl.mean() < TFRAC: return 0.0, 0.0, 0.0, mad
    dx, dy = sh[inl].mean(0)
    return float(dx), float(dy), 1.0, mad


def refine_m(prev, now, rel, stp, normal, height, K, excl=None, cap=0.6, method='pc', iters=None):
    fx, fy = K[0, 0], K[1, 1]
    R = np.asarray(rel, np.float64)
    res = res_pc if method == 'pc' else res_tile
    ef = float(excl.mean()) if excl is not None else 0.0
    if ef > XMAX:
        return R, dict(n=0, rot=np.zeros(3), st=1, ef=ef)
    dx, dy, r, mad = res(prev, now, R, stp, normal, height, K, excl)
    info = dict(dx0=dx, dy0=dy, r0=r, mad0=mad, n=0, rot=np.zeros(3), ef=ef)
    for _ in range(ITERS if iters is None else iters):
        if r < RMIN: break
        w = np.array([-dy / fy, dx / fx, 0.0])
        if np.degrees(np.linalg.norm(w)) > cap: break
        R2 = cv2.Rodrigues(w)[0] @ R
        dx2, dy2, r2, mad2 = res(prev, now, R2, stp, normal, height, K, excl)
        if mad2 > mad: break
        R, dx, dy, r, mad = R2, dx2, dy2, r2, mad2
        info['n'] += 1
    info.update(dx=dx, dy=dy, r=r, mad=mad, rot=cv2.Rodrigues(R @ np.asarray(rel).T)[0][:, 0], st=2 if info['n'] > 0 else 1)
    return R, info


# ---- T26b additions (flags off = T26 exactly) ----
TEXG = float(os.environ.get('MSF_TEXG', '6.0'))


def tex_frac(now, excl):
    """share of the view that is textured (grey gradient |Sobel|/8 >= TEXG per px) AND not masked."""
    gx = cv2.Sobel(now, cv2.CV_32F, 1, 0, ksize=3) / 8.0; gy = cv2.Sobel(now, cv2.CV_32F, 0, 1, ksize=3) / 8.0
    t = np.hypot(gx, gy) >= TEXG
    if excl is not None: t &= ~excl
    return float(t.mean())


def box_widen(b, lockm, big, margin):
    """V3: add the lock bbox (+ margin) and the bbox (+ margin) of every raw-mask component >= big share of the view. b: bool net-size."""
    H, W = b.shape; out = b.copy()
    def addbox(m):
        ys, xs = np.nonzero(m)
        if len(xs) == 0: return
        x0, x1, y0, y1 = xs.min(), xs.max(), ys.min(), ys.max(); mg = int(round(margin * max(x1 - x0 + 1, y1 - y0 + 1))) + 3
        out[max(0, y0 - mg):min(H, y1 + mg + 1), max(0, x0 - mg):min(W, x1 + mg + 1)] = True
    if lockm is not None: addbox(lockm)
    n, lab, st, _ = cv2.connectedComponentsWithStats(b.astype(np.uint8), connectivity=8)
    for k in range(1, n):
        if st[k, cv2.CC_STAT_AREA] >= big * H * W: addbox(lab == k)
    return out


class WTable:
    """V2: weight of the image correction by sensors' turn rate (deg/frame) bin x phase-correlation peak r0 bin (json from fitw26b.py)."""
    def __init__(self, path):
        import json; d = json.load(open(path)); self.tb = np.array(d['tb']); self.rb = np.array(d['rb']); self.w = np.array(d['w'])
    def __call__(self, turn, r0):
        return float(self.w[np.searchsorted(self.tb, turn, 'right'), np.searchsorted(self.rb, r0, 'right')])
