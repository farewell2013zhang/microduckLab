"""t61/corr61.py: CORRESPONDENCE TEST under the static-scene hypothesis (T61 S3 / S4, design 055 §107). Half resolution (180 x 320).
A pixel x of frame r HAS A CORRESPONDENCE in frame k if frame k shows matching appearance somewhere inside the region a STATIC point
could occupy:
  (a) static-scene warp: sensor rotation pre-warp (Hm = KH R_rk KH^-1) + the detector's own per-lag rotation residual (ref46.rot_correct
      om, when the lag is one of F's lags) = the efference-copy prediction;
  (b) full parallax range: the point may lie at ANY depth 1/rho, rho in [0, RHOMAX = 12.5 /m] (8 cm .. infinity): the whole epipolar
      segment u(rho) = rho (e0 - x e2, e1 - y e2) / (1 + rho Tz) is searched (samples <= 1 px apart), not one depth;
  (c) ego-motion error: a square window of +-J px around every sample, J = clip(ceil(JK x sigma_bg), JMIN, JMAX), sigma_bg = the background
      residual noise of that lag after rotation correction (F['sig'], robust median, i.e. measured per frame); without om (lag not in F)
      J is raised by JNOOM;
  patch scale: the 5x5 patch of frame k is sampled scaled by 1 / (1 + rho Tz) (a static patch at that depth looms / shrinks with the camera's
  forward translation);
  photometric tolerance (patch, see corr_): images blurred 3x3 (noise sd 3 + JPEG), per-pair exposure gain (median ratio) removed, colour (max channel)
  difference to the [min, max] envelope of frame k over the window must be <= TOL.
Result per pixel: 'match' (some in-image sample matches), 'fail' (every sample inside the image fails AND all samples are inside the image
= definite NO correspondence), 'unknown' (no in-image sample, or the failing search region leaves the image = out of view / entering view).
Fast-turn smear: a pair whose rotation exceeds SMEARDEG per frame is unknown everywhere (motion blur breaks appearance)."""
import os, sys
sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/t53/e51')
import numpy as np, cv2
import ref46 as M
H, W = M.H, M.W
CP = dict(RHOMAX=12.5, JK=2.5, JMIN=1, JMAX=3, JNOOM=1, TOL=12.0, BM=3, SMEARDEG=6.0, MAXS=48)
_ENV = {}


def env(clip, k, J):
    """blurred frame k and its min / max envelope over a (2J+1)^2 window (cached)"""
    key = (clip.tag, k, J)
    if key not in _ENV:
        im = cv2.blur(clip.img(k).astype(np.float32), (3, 3)); ker = np.ones((2 * J + 1, 2 * J + 1), np.uint8)
        _ENV[key] = (im, cv2.erode(im, ker), cv2.dilate(im, ker))
        if len(_ENV) > 120: _ENV.pop(next(iter(_ENV)))
    return _ENV[key]


def rot_field(om, xs, ys):
    """full image displacement of the small rotation om (rad, camera x y z) at pixels (xs, ys) - ref46.rot_basis before projection"""
    KH = M.KH; f = KH[0, 0]; xb = (xs - KH[0, 2]) / f; yb = (ys - KH[1, 2]) / KH[1, 1]
    ux = om[0] * f * xb * yb - om[1] * f * (1 + xb * xb) + om[2] * f * yb
    uy = om[0] * f * (1 + yb * yb) - om[1] * f * xb * yb - om[2] * f * xb
    return ux, uy


def corr(clip, r, k, xs=None, ys=None, F=None, J=None):
    if xs is not None and len(xs) > 12000:   # cv2.remap row limit: process in blocks
        outs = [corr_(clip, r, k, xs[i:i + 12000], ys[i:i + 12000], F, J) for i in range(0, len(xs), 12000)]
        info = outs[0][3]; info['best'] = np.concatenate([o[3]['best'] for o in outs]) if 'best' in info else None
        return tuple(np.concatenate([o[q] for o in outs]) for q in range(3)) + (info,)
    if xs is None:
        ys, xs = np.mgrid[0:H, 0:W]; ys = ys.ravel(); xs = xs.ravel()
        return corr(clip, r, k, xs, ys, F, J)
    return corr_(clip, r, k, xs, ys, F, J)


def corr_(clip, r, k, xs=None, ys=None, F=None, J=None):
    """correspondence of frame r pixels (xs, ys; default all) in frame k. Returns (match, fail, unknown) boolean arrays (flat over the pixels)
    and an info dict (J, pmax = max parallax length searched, gain)."""
    if xs is None:
        ys, xs = np.mgrid[0:H, 0:W]; ys = ys.ravel(); xs = xs.ravel()
    xs = xs.astype(np.float32); ys = ys.astype(np.float32); n = len(xs)
    Rk, tk = clip.rel(r, k); Hm = M.KH @ Rk @ np.linalg.inv(M.KH)
    ang = np.degrees(np.arccos(np.clip((np.trace(Rk) - 1) / 2, -1, 1)))
    info = dict(ang=float(ang))
    if ang / max(abs(k - r), 1) > CP['SMEARDEG']:
        info['why'] = 'smear'; return np.zeros(n, bool), np.zeros(n, bool), np.ones(n, bool), info
    om = None; sig = None
    if F is not None and k in list(F['ks']):
        j = list(F['ks']).index(k); om = F['om'][j] if 'om' in F else None; sig = float(np.asarray(F['sig'])[j])
    if J is None:
        if sig is None: sig = M.P['SIG0'] + M.P['SIGK'] * np.sqrt(abs(k - r))
        J = int(np.clip(np.ceil(CP['JK'] * sig), CP['JMIN'], CP['JMAX'])) + (0 if om is not None else CP['JNOOM'])
        J = min(J, CP['JMAX'] + CP['JNOOM'])
    info['J'] = J
    imk, mn, mx = env(clip, k, J)
    imr = cv2.blur(clip.img(r).astype(np.float32), (3, 3))
    e = M.KH @ Rk.T @ tk; Tz = float((Rk.T @ tk)[2])
    rx = e[0] - xs * e[2]; ry = e[1] - ys * e[2]
    bx, by = xs.copy(), ys.copy()
    if om is not None:
        ux, uy = rot_field(om, xs, ys); bx = bx + ux; by = by + uy
    # parallax samples: rho grid so that consecutive displacements differ by <= max(1, J) px at the worst pixel
    plen = np.hypot(rx, ry) * CP['RHOMAX'] / max(1 + CP['RHOMAX'] * Tz, 0.05); pmax = float(plen.max()) if n else 0.0
    ns = int(np.clip(np.ceil(pmax / max(1.0, J)), 1, CP['MAXS'])) + 1
    rhos = np.linspace(0, CP['RHOMAX'], ns + 1) if pmax > 0.5 else np.array([0.0])
    info['pmax'] = pmax; info['nrho'] = len(rhos)
    # exposure gain (robust, whole frame, rotation-only correspondence)
    q = Hm @ np.stack([bx[::17], by[::17], np.ones_like(bx[::17])]); qx = q[0] / q[2]; qy = q[1] / q[2]
    ok = (qx > 2) & (qx < W - 3) & (qy > 2) & (qy < H - 3)
    if ok.sum() > 50:
        a = imr[ys[::17][ok].astype(int), xs[::17][ok].astype(int)].mean(1); b = imk[qy[ok].astype(int), qx[ok].astype(int)].mean(1)
        g = float(np.clip(np.median(a + 1) / np.median(b + 1), 0.8, 1.25))
    else: g = 1.0
    info['gain'] = g
    # patch comparison: 5x5 patch of frame r (raw colour) vs the bilinear 5x5 patch of frame k at each candidate position
    imr0 = clip.img(r).astype(np.float32); imk0 = clip.img(k).astype(np.float32) * g
    oy, ox = np.mgrid[-2:3, -2:3]; ox = ox.ravel().astype(np.float32); oy = oy.ravel().astype(np.float32)
    PR = cv2.remap(imr0, (xs[:, None] + ox[None]).astype(np.float32), (ys[:, None] + oy[None]).astype(np.float32), cv2.INTER_NEAREST, borderMode=cv2.BORDER_REPLICATE)   # (n, 25, 3)
    match = np.zeros(n, bool); anyin = np.zeros(n, bool); anyout = np.zeros(n, bool); bm = CP['BM']; best = np.full(n, 1e9, np.float32)
    jit = [(dx, dy) for dy in range(-J, J + 1) for dx in range(-J, J + 1)]
    for rho in rhos:
        den = 1 + rho * Tz
        if den <= 0.05: continue
        px_ = bx + rho * rx / den; py_ = by + rho * ry / den
        q0 = Hm[0, 0] * px_ + Hm[0, 1] * py_ + Hm[0, 2]; q1 = Hm[1, 0] * px_ + Hm[1, 1] * py_ + Hm[1, 2]; q2 = Hm[2, 0] * px_ + Hm[2, 1] * py_ + Hm[2, 2]
        qx = q0 / q2; qy = q1 / q2
        inn = (qx >= bm) & (qx <= W - 1 - bm) & (qy >= bm) & (qy <= H - 1 - bm)
        anyin |= inn; anyout |= ~inn
        ii = np.nonzero(inn & ~match)[0]
        if not len(ii): continue
        for dx, dy in jit:
            if not len(ii): break
            sc = 1.0 / den   # a static patch at inverse depth rho is scaled by Z_r / Z_k = 1 / (1 + rho Tz) (looming while walking)
            mx_ = (qx[ii, None] + dx + sc * ox[None]).astype(np.float32); my_ = (qy[ii, None] + dy + sc * oy[None]).astype(np.float32)
            PK = cv2.remap(imk0, mx_, my_, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            d = np.abs(PK - PR[ii]).max(2).mean(1)
            best[ii] = np.minimum(best[ii], d)
            ok_ = d <= CP['TOL']; match[ii[ok_]] = True; ii = ii[~ok_]
    info['best'] = best
    fail = anyin & ~match & ~anyout
    unk = ~match & ~fail
    return match, fail, unk, info


def corr_map(clip, r, k, F=None, J=None):
    m, f, u, info = corr(clip, r, k, F=F, J=J)
    return m.reshape(H, W), f.reshape(H, W), u.reshape(H, W), info
