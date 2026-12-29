"""t45b/e4_45b.py: fixate42 E4 replica = verbatim copy of diag45/look45.py evid / fverdict / decide (look45 runs on import).
Plus Hpl (homography frame j -> i from camera poses + floor plane) and e4_window (4 consecutive frames, lock mask, -> verdict)."""
import numpy as np, cv2
MF, CMIN, EX, LO, WIN, TMAX = 0.25, 0.05, 1.0, 20.0, 4, 1.6


def evid(c, pc, H, m, s):
    """fixate42.Fixate._evidence generalised to scale s (1 = half res 180x320 as online, 2 = full res). c, pc float32 RGB at that
    scale; H full-res homography prev -> now; m bool mask at that scale. Thresholds in px scale with s."""
    Wd, Hd = 180 * s, 320 * s
    Sm = np.diag([s / 2, s / 2, 1.0]); Hh = Sm @ np.asarray(H, float) @ np.linalg.inv(Sm)
    wp = cv2.warpPerspective(pc, Hh, (Wd, Hd), flags=cv2.INTER_LINEAR, borderValue=(-1.0, -1.0, -1.0))
    val = wp[..., 0] >= 0
    gx = cv2.Sobel(c, cv2.CV_32F, 1, 0, ksize=3) / 8.0; gy = cv2.Sobel(c, cv2.CV_32F, 0, 1, ksize=3) / 8.0
    m2 = gx * gx + gy * gy; ch = m2.argmax(-1)[..., None]
    gxc = np.take_along_axis(gx, ch, -1)[..., 0]; gyc = np.take_along_axis(gy, ch, -1)[..., 0]
    mag = np.sqrt(gxc * gxc + gyc * gyc)
    dI = np.take_along_axis(c - wp, ch, -1)[..., 0]
    ys, xs = np.nonzero(m)
    if len(xs) == 0: return None
    x0, x1, y0, y1 = xs.min(), xs.max(), ys.min(), ys.max(); mw, mh = x1 - x0 + 1, y1 - y0 + 1
    ex_, ey_ = max(10 * s, mw // 2), max(10 * s, mh // 2)
    X0, X1, Y0, Y1 = max(0, x0 - ex_), min(Wd, x1 + ex_ + 1), max(0, y0 - ey_), min(Hd, y1 + ey_ + 1)
    roi = np.zeros(m.shape, bool); roi[Y0:Y1, X0:X1] = True
    thr = max(4.0, 0.3 * float(np.percentile(mag[roi], 90)))
    edge = (mag > thr) & val
    _, lab = cv2.connectedComponents((~edge & roi).astype(np.uint8), connectivity=4)
    touch = np.unique(lab[m & ~edge & roi]); touch = touch[touch > 0]
    reg = np.isin(lab, touch) | m
    k7 = 6 * s + 1; k21 = 20 * s + 1
    cand = edge & roi & (cv2.dilate(reg.astype(np.uint8), np.ones((k7, k7), np.uint8)) > 0)
    sn = np.clip(-dI / np.maximum(mag, 1e-3), -4.0 * s, 4.0 * s)
    bge = edge & (cv2.dilate(roi.astype(np.uint8), np.ones((k21, k21), np.uint8)) == 0)
    nb = int(bge.sum()); sig = float(np.median(np.abs(sn[bge]))) if nb >= 30 * s else 0.15 * s
    tm = max(0.35 * s, 2.5 * sig)
    ne = 0; wm = 0.0; wt = 0.0; Tn = np.zeros((2, 2)); A = []; bv = []; ww = []
    cx, cy = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
    yy, xx = np.nonzero(cand)
    if len(xx) == 0: return None
    ts = 8 * s; key = (yy // ts) * 64 + (xx // ts)
    o = np.argsort(key, kind='stable'); yy, xx, key = yy[o], xx[o], key[o]
    cuts = np.flatnonzero(np.diff(key)) + 1
    for ys_, xs_ in zip(np.split(yy, cuts), np.split(xx, cuts)):
        nn = len(xs_)
        if nn < 4 * s: continue
        g = mag[ys_, xs_]; s_ = sn[ys_, xs_]; w = float(g.sum()); ne += nn; wt += w
        if float(np.median(np.abs(s_))) > tm: wm += w
        nx, ny = gxc[ys_, xs_] / np.maximum(g, 1e-3), gyc[ys_, xs_] / np.maximum(g, 1e-3)
        Tn += np.array([[(g * nx * nx).sum(), (g * nx * ny).sum()], [(g * nx * ny).sum(), (g * ny * ny).sum()]])
        A.append(np.stack([nx, ny, nx * (xs_ - cx) + ny * (ys_ - cy)], -1)); bv.append(s_); ww.append(g)
    if ne < 15 * s or wt <= 0: return None
    cond = float(np.linalg.eigvalsh(Tn)[0] / max(np.trace(Tn), 1e-6))
    A = np.concatenate(A); bv = np.concatenate(bv); ww = np.concatenate(ww)
    try: exr = float(np.linalg.lstsq(A * ww[:, None], bv * ww, rcond=None)[0][2])
    except Exception: exr = 0.0
    return dict(mf=round(float(wm / wt), 3), cond=round(cond, 3), ne=ne, ex=round(exr, 4), tm=round(tm, 3), nb=nb, sig=round(sig, 3))


def fverdict(e):
    if e is None: return None
    if e['mf'] >= MF or abs(e['ex']) >= EX: return 'move'
    if e['mf'] < 0.5 * MF and e['cond'] >= CMIN: return 'still'
    return None


def decide(v):
    n_ = len(v); nm, ns = v.count('move'), v.count('still')
    if n_ == 0: return 'none'
    if nm * 2 >= n_ and nm > 0: return 'ok'
    if ns * 2 > n_: return 'rej'
    return 'unk'

def Hpl(K, Ri, Ci, Rj, Cj, nr, h):
    """homography frame j -> frame i (floor plane: normal nr in cam i coords pointing to the floor, camera height h) as look45.Hm"""
    rel = Ri.T @ Rj; stp = Ri.T @ (Cj - Ci)
    return K @ (rel + np.outer(stp, nr) / max(h, 1e-6)) @ np.linalg.inv(K)


def e4_window(fr, K):
    """fr: consecutive frames [dict(rgb full, R, C, nr, h, mask half bool)] (first one = previous picture only) -> (decision, per-frame)"""
    vs = []
    for a, b in zip(fr[:-1], fr[1:]):
        ch = cv2.resize(b['rgb'], (180, 320), interpolation=cv2.INTER_AREA).astype(np.float32)
        ph = cv2.resize(a['rgb'], (180, 320), interpolation=cv2.INTER_AREA).astype(np.float32)
        H = Hpl(K, b['R'], b['C'], a['R'], a['C'], b['nr'], b['h'])
        vs.append(fverdict(evid(ch, ph, H, b['mask'], 1)))
    return decide(vs), vs
