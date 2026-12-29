"""t48/core48.py: raw flow cache (DIS flows + photometric error + in-bounds, no thresholds baked in) and F builder.
build_F(clip, r) == ref47.get_F(clip, r) (t47 frozen detector) when the parameters are unchanged; the cache lets the later stages be
re-run with other parameters without recomputing the ~20 DIS flows per frame."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, cv2
import ref46 as M
H, W = M.H, M.W
CACHE = '/Users/samsung-pc/MicroduckLab/nav_work/nav/t48/cache'


def raw(clip, r, cache=CACHE, store=True):
    fn = f'{cache}/{clip.tag}_{r:06d}.raw.npz' if cache else None
    if fn and os.path.exists(fn):
        Z = np.load(fn); n = len(Z['ks'])
        return dict(ks=Z['ks'], fl=Z['fl'], ph=Z['ph'], inb=np.unpackbits(Z['inb'])[:n * H * W].reshape(n, H, W).astype(bool))
    Ir = clip.img(r); Gr = M.gray(Ir)
    ks = sorted(r + s * L for L in M.P['LAGS'] for s in (-1, 1) if 0 <= r + s * L < clip.n)
    FL = []; PH = []; IN = []
    for k in ks:
        Rk, tk = clip.rel(r, k); Hm = M.KH @ Rk @ np.linalg.inv(M.KH)
        Ik = clip.img(k)
        Ikw = cv2.warpPerspective(Ik, Hm, (W, H), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE)
        inb = cv2.warpPerspective(np.ones((H, W), np.uint8), Hm, (W, H), flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP) > 0
        fl = M.dis().calc(Gr, M.gray(Ikw), None)
        mx = M.XX + fl[..., 0]; my = M.YY + fl[..., 1]
        Iw2 = cv2.remap(Ikw, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        inb2 = cv2.remap(inb.astype(np.uint8), mx, my, cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0) > 0
        ph = np.abs(Iw2.astype(np.int16) - Ir.astype(np.int16)).max(-1)
        FL.append(fl.astype(np.float16)); PH.append(np.minimum(ph, 255).astype(np.uint8)); IN.append(inb2)
    R = dict(ks=np.array(ks), fl=np.array(FL), ph=np.array(PH), inb=np.array(IN))
    if fn and store:
        np.savez(fn + '.tmp.npz', ks=R['ks'], fl=R['fl'], ph=R['ph'], inb=np.packbits(R['inb'])); os.replace(fn + '.tmp.npz', fn)
    return R


def frame_rel(clip, r, Rw):
    """ref46.frame_rel from the raw cache (same maths, BM / PHOTO / GMIN applied here)"""
    Ir = clip.img(r)
    l1, l2, nx, ny = M.struct(Ir)
    tex = l1 >= M.P['GMIN']
    bm = M.P['BM']
    if bm > 0: tex[:bm] = False; tex[-bm:] = False; tex[:, :bm] = False; tex[:, -bm:] = False
    D = []; V = []; S = []; TAU = []; LAG = []; FM = []
    for i, k in enumerate(Rw['ks']):
        k = int(k); fl = Rw['fl'][i].astype(np.float32)
        mx = M.XX + fl[..., 0]; my = M.YY + fl[..., 1]
        valid = Rw['inb'][i] & (Rw['ph'][i] < M.P['PHOTO']) & (mx > bm) & (mx < W - 1 - bm) & (my > bm) & (my < H - 1 - bm)
        Rk, tk = clip.rel(r, k)
        e = M.KH @ Rk.T @ tk; rx = e[0] - M.XX * e[2]; ry = e[1] - M.YY * e[2]
        D.append(fl[..., 0] * nx + fl[..., 1] * ny); V.append(valid & tex); FM.append(np.hypot(fl[..., 0], fl[..., 1]).astype(np.float32))
        S.append(rx * nx + ry * ny); TAU.append(clip.T[k] - clip.T[r]); LAG.append(k - r)
    F = dict(r=r, ks=list(Rw['ks']), D=np.array(D), V=np.array(V), S=np.array(S), tau=np.array(TAU), lag=np.array(LAG), tex=tex,
             FM=np.array(FM), nx=nx, ny=ny, l1=l1, l2=l2)
    M.rot_correct(F)
    return F


def build_F(clip, r, cache=CACHE, store=True):
    F = frame_rel(clip, r, raw(clip, r, cache, store))
    best = M.fit_pixels(F)
    regs, mv, cand = M.regions(F, best, clip.img(r))
    F['regs'] = [dict(mask=g['mask'], fit=g['fit'], npx=g['npx']) for g in regs]
    F['cand'] = [dict(mask=g['mask'], fit=g['fit'], npx=g['npx']) for g in cand]
    F['zbest'] = best['z']; F['gbest'] = best['g']; F['mv'] = mv
    return F
