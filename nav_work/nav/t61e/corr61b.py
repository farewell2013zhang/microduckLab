"""t61b/corr61b.py: t61/corr61.corr_ copied with (1) an extra image offset OFF (px, in frame k) added after the static warp = the local
re-registration shift measured on the region's ring (pose-error compensation), J given explicitly; (2) per-pixel best inverse depth brho
(the rho sample with the smallest patch difference) and the epipolar direction returned in info. Logic otherwise identical."""
import sys
sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/t61')
from corr61 import *
from corr61 import env, rot_field, CP, M, H, W
import numpy as np, cv2


def corr_off(clip, r, k, xs, ys, off=(0.0, 0.0), J=1, om=None):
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
    match = np.zeros(n, bool); anyin = np.zeros(n, bool); anyout = np.zeros(n, bool); bm = CP['BM']; best = np.full(n, 1e9, np.float32); brho = np.full(n, np.nan, np.float32)
    jit = [(dx, dy) for dy in range(-J, J + 1) for dx in range(-J, J + 1)]
    for rho in rhos:
        den = 1 + rho * Tz
        if den <= 0.05: continue
        px_ = bx + rho * rx / den; py_ = by + rho * ry / den
        q0 = Hm[0, 0] * px_ + Hm[0, 1] * py_ + Hm[0, 2]; q1 = Hm[1, 0] * px_ + Hm[1, 1] * py_ + Hm[1, 2]; q2 = Hm[2, 0] * px_ + Hm[2, 1] * py_ + Hm[2, 2]
        qx = q0 / q2 + off[0]; qy = q1 / q2 + off[1]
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
            bb = d < best[ii]; brho[ii[bb]] = rho; best[ii] = np.minimum(best[ii], d)
            ok_ = d <= CP['TOL']; match[ii[ok_]] = True; ii = ii[~ok_]
    info['best'] = best; info['brho'] = brho; info['rdir'] = (float(e[0]), float(e[1]), float(e[2])); info['Tz'] = Tz
    fail = anyin & ~match & ~anyout
    unk = ~match & ~fail
    return match, fail, unk, info


