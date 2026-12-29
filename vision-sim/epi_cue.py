"""Design 055 T7f: the per-pixel parallax-test cue (nav_work/nav/t7f/epi2.py, from t7e/epi.py) as 2 input channels for the
motion net (Be7f). The robot computes them from what it has: this frame, the frame before, a frame k back (the most recent with
the sensors composed camera step >= 3 cm, k <= 6) and the frame k//2 back (ghost check), each with the sensors camera step.
score = max(z_1frame, min(z_long, z_mid))  (long baseline for walking, the mid frame removes the ghost a mover leaves where it
was k frames ago); conf = the 1-frame confidence. Channels: log1p(score) / 4, log1p(conf) / 4."""
import numpy as np, cv2

NEAREST_DEPTH_M = 0.1      # vision-sim/scene_tracker.NEAREST_DEPTH_M
FLOOR_MARGIN = 0.7         # rho_lo = 0.7 * floor rho (sensor height / normal errors)
TAU = 0.4                  # px at the fine level: displacement anyone may have for free (rotation error, resampling)
LIN = 2.0                  # px at the level: beyond this the linear brightness model is not trusted
SIGMA_FLOOR = 0.7          # grey levels: least noise (clean renders / JPEG)
BLUR = 1.0                 # px Gaussian before differentiating (extends the linear range)
ROT_FRAC = 0.1             # the rotation's own error: 10 % of the shift it causes at the pixel is free (timing, gyro scale)
PHOTO_TOL = 0.03           # 3 % of the brightness is free (exposure / light changes, clipped whites)
IT_SIGMA_FLOOR = 0.5       # grey levels: least noise of It per frame after the blur (JPEG, rendering)
LAPLACE_3 = np.array([[1, -2, 1], [-2, 4, -2], [1, -2, 1]], np.float32)


GAIN_MODE = ['robust']      # 'ratio' = t7e


def robust_gain(a, b, valid):
    """T7f: global brightness change (light switched / exposure): per channel a ~ g b + o fitted robustly (least squares,
    then twice on the pixels within 2.5 robust sd of the fit) over the valid unclipped part (every 2nd pixel). Movers,
    parallax and shadows are the outliers. g in [0.5, 2], o in +-60 grey levels. Returns b mapped onto a's brightness."""
    out = b.copy()
    va = valid[::2, ::2]
    for c in range(3):
        x = b[::2, ::2, c][va]; y = a[::2, ::2, c][va]
        m = (x > 4) & (x < 251) & (y > 4) & (y < 251)
        if m.sum() < 50: continue
        x, y = x[m].astype(np.float64), y[m].astype(np.float64)
        keep = np.ones(len(x), bool); g, o = 1.0, 0.0
        for _ in range(3):
            xx, yy = x[keep], y[keep]
            if len(xx) < 30: break
            vx = xx.var()
            g = float(((xx - xx.mean()) * (yy - yy.mean())).mean() / vx) if vx > 4 else float(np.median(yy) / max(np.median(xx), 1))
            g = float(np.clip(g, 0.5, 2.0)); o = float(np.clip(np.median(yy - g * xx), -60, 60))
            r = y - g * x - o
            s = 1.4826 * np.median(np.abs(r - np.median(r))) + 0.5
            keep = np.abs(r) < 2.5 * s
        out[..., c] = g * b[..., c] + o
    return out


def noise_sigma(gray):
    r = cv2.filter2D(gray.astype(np.float32), -1, LAPLACE_3)[1:-1, 1:-1]
    return float(np.median(np.abs(r))) / (0.6745 * 6.0)


def _level(now, prev, R, t, K, normal, height, lvl):
    h, w = now.shape[:2]
    Hr = K @ R @ np.linalg.inv(K)
    nowf = now.astype(np.float32); prevf = prev.astype(np.float32)
    sig = max(noise_sigma(cv2.cvtColor(now, cv2.COLOR_RGB2GRAY)), SIGMA_FLOOR)
    pr = cv2.warpPerspective(prevf, Hr, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    valid = cv2.warpPerspective(np.ones((h, w), np.uint8), Hr, (w, h), flags=cv2.INTER_NEAREST) > 0
    valid = cv2.erode(valid.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    a = cv2.GaussianBlur(nowf, (0, 0), BLUR); b = cv2.GaussianBlur(pr, (0, 0), BLUR)
    sig_b = max(sig * 0.3, IT_SIGMA_FLOOR)   # noise after a sigma-1 Gaussian: 1 / (2 sqrt(pi) sigma) ~ 0.28
    if GAIN_MODE[0] == 'ratio':   # t7e: per channel gain (median ratio over the valid part)
        for c in range(3):
            m = valid & (b[..., c] > 8) & (a[..., c] > 8) & (a[..., c] < 250) & (b[..., c] < 250)
            if m.sum() > 50: b[..., c] *= float(np.clip(np.median(a[..., c][m] / b[..., c][m]), 0.8, 1.25))
    else:
        b = robust_gain(a, b, valid)
    It = a - b
    g = 0.5 * (a + b)
    gx = np.stack([cv2.Sobel(g[..., c], cv2.CV_32F, 1, 0, ksize=3) / 8 for c in range(3)], -1)
    gy = np.stack([cv2.Sobel(g[..., c], cv2.CV_32F, 0, 1, ksize=3) / 8 for c in range(3)], -1)
    u, v = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    ex = t[2] * (u - cx) - fx * t[0]; ey = t[2] * (v - cy) - fy * t[1]
    A = gx * ex[..., None] + gy * ey[..., None]                      # (h, w, 3): d It / d rho
    # allowed inverse depth
    n1 = R @ np.asarray(normal, float); den = float(height) + float(n1 @ t)
    ray_s = (n1[0] * (u - cx) / fx + n1[1] * (v - cy) / fy + n1[2])
    rho_f = np.where((ray_s > 0) & (den > 1e-3), ray_s / max(den, 1e-3), 0.0)
    lo = FLOOR_MARGIN * rho_f; hi = np.full_like(lo, 1.0 / NEAREST_DEPTH_M)
    aa = (A * A).sum(-1)
    rho_hat = np.where(aa > 1e-6, (It * A).sum(-1) / np.maximum(aa, 1e-6), lo)
    rho = np.clip(rho_hat, lo, np.maximum(lo, hi))
    r = It - rho[..., None] * A
    gm = np.sqrt(gx * gx + gy * gy)
    # the rotation's shift at each pixel (Hr maps the old pixel to the new one; its size ~ the inverse's)
    den_r = Hr[2, 0] * u + Hr[2, 1] * v + Hr[2, 2]
    rs = np.hypot((Hr[0, 0] * u + Hr[0, 1] * v + Hr[0, 2]) / den_r - u, (Hr[1, 0] * u + Hr[1, 1] * v + Hr[1, 2]) / den_r - v)
    tau = TAU / (2 ** lvl) + ROT_FRAC * rs
    rr = np.maximum(np.abs(r) - gm * tau[..., None] - PHOTO_TOL * g, 0)
    z = np.sqrt((rr * rr).mean(-1)) / (np.sqrt(2) * sig_b)
    conf = np.sqrt((gm * gm).mean(-1)) / (np.sqrt(2) * sig_b) / (2 ** lvl)
    disp = rho * np.hypot(ex, ey)
    conf = np.where(valid & (disp <= LIN), conf, 0.0)
    z = np.where(conf > 0, z, 0.0)
    return z.astype(np.float32), conf.astype(np.float32), rho_hat, rho_f


def epi_evidence(now, prev, R, t, K, normal, height, levels=2, detail=False):  # (levels=3 for the long baseline)
    """now, prev uint8 RGB at the net size (h, w, 3); K at that size. -> score z (noise units of the residual no still
    point could have), confidence (noise units a 1-px motion would give; ~0 = unknown), both float32 (h, w)."""
    h, w = now.shape[:2]
    t = np.asarray(t, float)
    best_z, best_c = None, None
    a, b, Kl = now, prev, K.astype(float).copy()
    for lvl in range(levels):
        if lvl:
            a = cv2.resize(a, (a.shape[1] // 2, a.shape[0] // 2), interpolation=cv2.INTER_AREA)
            b = cv2.resize(b, (b.shape[1] // 2, b.shape[0] // 2), interpolation=cv2.INTER_AREA)
            Kl = Kl.copy(); Kl[:2] *= 0.5; Kl[0, 2] -= 0.25; Kl[1, 2] -= 0.25
        z, c, _, _ = _level(a, b, R, t, Kl, normal, height, lvl)
        if lvl:
            z = cv2.resize(z, (w, h), interpolation=cv2.INTER_LINEAR); c = cv2.resize(c, (w, h), interpolation=cv2.INTER_LINEAR)
        if best_z is None:
            best_z, best_c = z, c
        else:
            take = c > best_c
            best_z = np.where(take, z, best_z); best_c = np.where(take, c, best_c)
    return np.minimum(best_z, 500).astype(np.float32), np.minimum(best_c, 50).astype(np.float32)


# ------------------------------------------------------------------ T7f long baseline
LONG_T = 0.03      # m: the past frame is the most recent one whose camera is >= 3 cm away (sensors' composed step)
LONG_CAP = 6       # frames at most (~0.4 s at 15 fps)


def compose(steps):
    """steps: [(R_j, t_j)] oldest first, X_j = R_j X_{j-1} + t_j -> (R, t) from the first one's previous frame to the last."""
    R = np.eye(3); t = np.zeros(3)
    for Rj, tj in steps:
        R = Rj @ R; t = Rj @ t + np.asarray(tj, float)
    return R, t


def long_pair(steps_back, cap=LONG_CAP, need=LONG_T):
    """steps_back: [(R, t)] newest first (the step into now, then the one before ...), as many as are known (contiguous
    frames). -> (k, R, t): the most recent k with |t| >= need, else the largest k available (<= cap)."""
    R = np.eye(3); t = np.zeros(3); k = 0
    for Rj, tj in steps_back[:cap]:
        # prepend an older step: X_now = R X_j ; X_j = Rj X_{j-1} + tj
        t = R @ np.asarray(tj, float) + t; R = R @ Rj; k += 1
        if np.linalg.norm(t) >= need: break
    return k, R, t


def epi_two(now, prev, R1, t1, n1, h1, past, Rk, tk, nk, hk, K):
    """1-frame and long-baseline evidence. -> z1, c1, zk, ck (float32 (h, w)); past None -> zk = ck = 0."""
    z1, c1 = epi_evidence(now, prev, R1, t1, K, n1, h1)
    if past is None:
        return z1, c1, np.zeros_like(z1), np.zeros_like(c1)
    zk, ck = epi_evidence(now, past, Rk, tk, K, nk, hk, levels=3)
    return z1, c1, zk, ck


EPI_CH = 2


def epi_channels(now, prev, R1, t1, n1, h1, K, past=None, mid=None):
    """now, prev uint8 RGB at the net's size, K at that size; past / mid: (frame, R, t, normal, height) from that frame to now
    (past None: the 1-frame cue alone; mid None: k // 2 = 1 -> the 1-frame score). -> float32 (h, w, 2)."""
    z1, c1 = epi_evidence(now, prev, R1, t1, K, n1, h1)
    s = z1
    if past is not None:
        zk, _ = epi_evidence(now, past[0], past[1], past[2], K, past[3], past[4], levels=3)
        zm = epi_evidence(now, mid[0], mid[1], mid[2], K, mid[3], mid[4], levels=3)[0] if mid is not None else z1  # mid None: k // 2 = 1, the frame before
        s = np.maximum(z1, np.minimum(zk, zm))
    return np.stack([np.log1p(s) / 4, np.log1p(c1) / 4], -1).astype(np.float32)


def history_pairs(frames, steps, floors):
    """From a history (oldest first): frames[j] uint8, steps[j] = (R, t) INTO frame j from frame j-1 (None if unknown /
    a gap), floors[j] = (normal, height) of frame j. The last one is now. -> (prev, R1, t1, n1, h1, past, mid) for
    epi_channels; past / mid None if fewer than 2 contiguous steps."""
    n = len(frames)
    R1, t1 = steps[-1]; n1, h1 = floors[-2]
    back = []
    for j in range(n - 1, max(n - 1 - LONG_CAP, 0), -1):
        if steps[j] is None: break
        back.append(steps[j])
    k, Rk, tk = long_pair(back)
    past = mid = None
    if k >= 2:
        past = (frames[n - 1 - k], Rk, tk) + tuple(floors[n - 1 - k])
        m = k // 2
        if m >= 2:
            Rm, tm = compose(list(reversed(back[:m])))
            mid = (frames[n - 1 - m], Rm, tm) + tuple(floors[n - 1 - m])
    return frames[-2], R1, t1, n1, h1, past, mid
