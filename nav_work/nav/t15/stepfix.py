"""t15/stepfix.py: design 055 T15 - online picture-based refinement of the sensors' camera step (rotation only).
refine(prev, now, rel, stp, normal, height, K) -> rel', info.  prev/now: small grey float32 pictures (the net's 90 x 160 or a
pyramid level); rel/stp: X_now = rel X_prev + stp (cv2 camera axes); normal/height: floor in the previous camera.
Method: carry prev to now by the floor homography of the given step, phase-correlate (Hann window) the carried picture with
now -> one global residual shift (dx, dy) -> small extra rotation about the camera y / x axes (dx/fx, -dy/fy), applied on
top of rel; ITERS rounds. Phase correlation keeps the dominant (background) peak, so a mover that covers less of the frame
does not pull it. Guards: peak response >= RMIN, correction <= MAXDEG per round, and the mean absolute difference over the
valid area must not grow (else the round is rejected). Translation untouched (floor homography keeps the parallax model)."""
import os, numpy as np, cv2

ITERS = int(os.environ.get('SF_ITERS', '2'))
RMIN = float(os.environ.get('SF_RMIN', '0.08'))
MAXDEG = float(os.environ.get('SF_MAXDEG', '4.0'))
XMAX = float(os.environ.get('SF_XMAX', '0.4'))
_win = {}


def _carry(prev, rel, stp, normal, height, K):
    H = K @ (rel + np.outer(stp, normal) / max(float(height), 1e-6)) @ np.linalg.inv(K)
    h, w = prev.shape
    out = cv2.warpPerspective(prev, H, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
    val = cv2.warpPerspective(np.ones((h, w), np.uint8), H, (w, h), flags=cv2.INTER_NEAREST) > 0
    return out, val


def residual(prev, now, rel, stp, normal, height, K, excl=None):
    """(dx, dy, response, mean abs diff on the valid area) of the carried prev vs now. excl (bool, now's size): pixels left out
    (T15 SF_EXCL: the net's last moving mask, so a mover that fills the view cannot be taken for the camera's turn)."""
    c, v = _carry(prev, rel, stp, normal, height, K)
    if excl is not None:
        v = v & ~excl; mu = float(now[~excl].mean()) if (~excl).any() else 0.0
        now = np.where(excl, mu, now).astype(np.float32)
    c = np.where(v, c, now)
    key = now.shape
    if key not in _win: _win[key] = cv2.createHanningWindow((now.shape[1], now.shape[0]), cv2.CV_32F)
    mad = float(np.abs(c - now)[v].mean()) if v.any() else np.inf
    (dx, dy), r = cv2.phaseCorrelate(c, now.copy(), _win[key])   # copy: phaseCorrelate windows its input in place
    return dx, dy, r, mad


def refine(prev, now, rel, stp, normal, height, K, iters=None, excl=None):
    fx, fy = K[0, 0], K[1, 1]
    R = np.asarray(rel, np.float64)
    if excl is not None and excl.mean() > XMAX:   # mover covers too much of the view: keep the sensors' step
        dx, dy, r, mad = residual(prev, now, R, stp, normal, height, K, excl)
        return R, dict(dx0=dx, dy0=dy, r0=r, mad0=mad, n=0, rot=np.zeros(3), dx=dx, dy=dy, r=r, mad=mad)
    dx, dy, r, mad = residual(prev, now, R, stp, normal, height, K, excl)
    info = dict(dx0=dx, dy0=dy, r0=r, mad0=mad, n=0, rot=np.zeros(3))
    for _ in range(ITERS if iters is None else iters):
        if r < RMIN: break
        w = np.array([-dy / fy, dx / fx, 0.0])
        if np.degrees(np.linalg.norm(w)) > MAXDEG: break
        R2 = cv2.Rodrigues(w)[0] @ R
        dx2, dy2, r2, mad2 = residual(prev, now, R2, stp, normal, height, K, excl)
        if mad2 > mad: break
        R, dx, dy, r, mad = R2, dx2, dy2, r2, mad2
        info['n'] += 1
    info.update(dx=dx, dy=dy, r=r, mad=mad, rot=cv2.Rodrigues(R @ np.asarray(rel).T)[0][:, 0])
    return R, info
