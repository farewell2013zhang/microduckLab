"""t49/core51.py: raw flow cache access (t48/cache READ-ONLY, never written) + CHAINED long-lag flows + F builder.
CHAIN (user: near targets with large displacement must not be dropped): the flow r -> r+L is also composed from short steps
(2 and 4 frames) along the tracked point: x -> m_{r,r+L'}(x) -> step flow of frame r+L' sampled there -> ... ; every step pre-warped
by the camera ego-rotation (sensor, as in t46). Per pixel the cheapest valid path (accumulated step noise) is kept. A chained flow
is used where the direct DIS flow is invalid (CHAIN=1), or also where both are valid but disagree by > 3 sigma (CHAIN=3).
Noise of a chained flow: per step (SIG0^2 + (REL |step|)^2) summed -> FM_eff = sqrt(sum |step|^2)."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, cv2
import ref46 as M
H, W = M.H, M.W
CACHE48 = '/Users/samsung-pc/MicroduckLab/nav_work/nav/t48/cache'      # read-only
SCACHE = '/Users/samsung-pc/MicroduckLab/nav_work/nav/t53/e51/cache_s'     # short-step flows of frames not in t48/cache
CX = dict(CHAIN=0, STEPS=(2, 4), CMIN=3, DISAG=3.0)
_STEP = {}     # (tag, b) -> {s: (fl float32, valid bool)}
# t53: t48/cache flows were computed on the OLD (clipped) frames -> not used for a reference frame within 30 frames (max lag) of a
# frame that t53/compose53 replaced
import json as _json
_FIX = {}
def _dirty(tag, r):
    if tag not in _FIX:
        p = f'/Users/samsung-pc/MicroduckLab/nav_work/nav/t53/res/compose53_{tag}.jsonl'
        _FIX[tag] = np.array(sorted(_json.loads(l)['i'] for l in open(p))) if os.path.exists(p) else np.zeros(0, int)
    a = _FIX[tag]; k = np.searchsorted(a, r - 30)
    return k < len(a) and a[k] <= r + 30
def _c48(tag, r): return None if _dirty(tag, r) else CACHE48


def _load(fn):
    Z = np.load(fn); n = len(Z['ks'])
    return dict(ks=Z['ks'], fl=Z['fl'], ph=Z['ph'], inb=np.unpackbits(Z['inb'])[:n * H * W].reshape(n, H, W).astype(bool))


def raw(clip, r, cache=None, store=True):
    for d in (_c48(clip.tag, r), cache):
        if d and os.path.exists(f'{d}/{clip.tag}_{r:06d}.raw.npz'): return _load(f'{d}/{clip.tag}_{r:06d}.raw.npz')
    Ir = clip.img(r); Gr = M.gray(Ir)
    ks = sorted(r + s * L for L in M.P['LAGS'] for s in (-1, 1) if 0 <= r + s * L < clip.n)
    FL = []; PH = []; IN = []
    for k in ks:
        fl, ph, inb2 = _flow(clip, r, k, Ir, Gr)
        FL.append(fl.astype(np.float16)); PH.append(np.minimum(ph, 255).astype(np.uint8)); IN.append(inb2)
    R = dict(ks=np.array(ks), fl=np.array(FL), ph=np.array(PH), inb=np.array(IN))
    if cache and store and os.path.abspath(cache) != os.path.abspath(CACHE48):
        fn = f'{cache}/{clip.tag}_{r:06d}.raw.npz'
        np.savez(fn + '.tmp.npz', ks=R['ks'], fl=R['fl'], ph=R['ph'], inb=np.packbits(R['inb'])); os.replace(fn + '.tmp.npz', fn)
    return R


def _flow(clip, r, k, Ir=None, Gr=None):
    if Ir is None: Ir = clip.img(r); Gr = M.gray(Ir)
    Rk, tk = clip.rel(r, k); Hm = M.KH @ Rk @ np.linalg.inv(M.KH)
    Ik = clip.img(k)
    Ikw = cv2.warpPerspective(Ik, Hm, (W, H), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE)
    inb = cv2.warpPerspective(np.ones((H, W), np.uint8), Hm, (W, H), flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP) > 0
    fl = M.dis().calc(Gr, M.gray(Ikw), None)
    mx = M.XX + fl[..., 0]; my = M.YY + fl[..., 1]
    Iw2 = cv2.remap(Ikw, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    inb2 = cv2.remap(inb.astype(np.uint8), mx, my, cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0) > 0
    ph = np.abs(Iw2.astype(np.int16) - Ir.astype(np.int16)).max(-1)
    return fl, ph, inb2


def _valid(fl, ph, inb):
    bm = M.P['BM']; mx = M.XX + fl[..., 0]; my = M.YY + fl[..., 1]
    return inb & (ph < M.P['PHOTO']) & (mx > bm) & (mx < W - 1 - bm) & (my > bm) & (my < H - 1 - bm)


def steps(clip, b, cache=None):
    """step flows of frame b (b -> b +- s, s in STEPS): from t48/cache, the run cache, the short cache or computed (stored in SCACHE)"""
    key = (clip.tag, b)
    if key in _STEP: return _STEP[key]
    need = [b + sg * s for s in CX['STEPS'] for sg in (-1, 1) if 0 <= b + sg * s < clip.n]
    out = {}
    src = None
    for d in (_c48(clip.tag, b), cache):
        if d and os.path.exists(f'{d}/{clip.tag}_{b:06d}.raw.npz'): src = f'{d}/{clip.tag}_{b:06d}.raw.npz'; break
    if src:
        R = _load(src); ks = list(R['ks'])
        for k in need:
            i = ks.index(k); fl = R['fl'][i].astype(np.float32); out[k - b] = (fl, _valid(fl, R['ph'][i], R['inb'][i]))
    else:
        fn = f'{SCACHE}/{clip.tag}_{b:06d}.s.npz'
        if os.path.exists(fn):
            Z = np.load(fn)
            for i, s in enumerate(Z['s']):
                out[int(s)] = (Z['fl'][i].astype(np.float32), np.unpackbits(Z['v'][i])[:H * W].reshape(H, W).astype(bool))
        else:
            Ir = clip.img(b); Gr = M.gray(Ir)
            for k in need:
                fl, ph, inb = _flow(clip, b, k, Ir, Gr); out[k - b] = (fl.astype(np.float32), _valid(fl, ph, inb))
            if SCACHE:
                os.makedirs(SCACHE, exist_ok=True); ss = sorted(out)
                np.savez(fn + '.tmp.npz', s=np.array(ss), fl=np.array([out[s][0].astype(np.float16) for s in ss]),
                         v=np.array([np.packbits(out[s][1]) for s in ss])); os.replace(fn + '.tmp.npz', fn)
    _STEP[key] = out
    if len(_STEP) > 140: _STEP.pop(next(iter(_STEP)))
    return out


def _hom(clip, a, k):
    Rk, _ = clip.rel(a, k); return M.KH @ Rk @ np.linalg.inv(M.KH)


def _apply(Hm, x, y):
    q0 = Hm[0, 0] * x + Hm[0, 1] * y + Hm[0, 2]; q1 = Hm[1, 0] * x + Hm[1, 1] * y + Hm[1, 2]; q2 = Hm[2, 0] * x + Hm[2, 1] * y + Hm[2, 2]
    return q0 / q2, q1 / q2


def chain(clip, r, Rw, cache=None):
    """chained maps for every |L| = CMIN..30 (both signs); returns {L: (fl in r's rotation-prewarped coords for lag L, valid, var, FMeff)}"""
    sig0 = M.P['SIG0']; REL = M.P['REL']; Lmax = max(M.P['LAGS'])
    ks = list(Rw['ks']); out = {}
    for sg in (-1, 1):
        mp = {}   # |L| -> (X, Y abs coords in frame r+sg*L, valid, var, m2)
        for L in range(1, Lmax + 1):
            k = r + sg * L
            if not (0 <= k < clip.n): break
            cands = []
            if k in ks:   # direct
                i = ks.index(k); fl = Rw['fl'][i].astype(np.float32); v = _valid(fl, Rw['ph'][i], Rw['inb'][i])
                X, Y = _apply(_hom(clip, r, k), M.XX + fl[..., 0], M.YY + fl[..., 1]); m2 = fl[..., 0] ** 2 + fl[..., 1] ** 2
                cands.append((X, Y, v, sig0 ** 2 + REL ** 2 * m2, m2, True))
            if L >= CX['CMIN']:
                for s in CX['STEPS']:
                    if L - s < 1 or (L - s) not in mp: continue
                    b = r + sg * (L - s); st = steps(clip, b, cache).get(sg * s)
                    if st is None: continue
                    X0, Y0, v0, var0, m20 = mp[L - s]
                    fl = cv2.remap(st[0], X0.astype(np.float32), Y0.astype(np.float32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
                    vs = cv2.remap(st[1].astype(np.uint8), X0.astype(np.float32), Y0.astype(np.float32), cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0) > 0
                    X, Y = _apply(_hom(clip, b, k), X0 + fl[..., 0], Y0 + fl[..., 1]); s2 = fl[..., 0] ** 2 + fl[..., 1] ** 2
                    cands.append((X, Y, v0 & vs, var0 + sig0 ** 2 + REL ** 2 * s2, m20 + s2, False))
            if not cands: continue
            # per pixel: cheapest valid candidate (the chain state uses the best path, direct included)
            best = None
            for c in cands:
                cost = np.where(c[2], c[3], np.inf)
                if best is None: best = [c[0].copy(), c[1].copy(), c[2].copy(), c[3].copy(), c[4].copy(), cost]; continue
                u = cost < best[5]
                for q in range(5): best[q][u] = c[q][u]
                best[5][u] = cost[u]
            mp[L] = tuple(best[:5])
            if k in ks:
                X, Y, v, var, m2 = mp[L]
                xr, yr = _apply(np.linalg.inv(_hom(clip, r, k)), X, Y)
                out[sg * L] = (np.dstack([xr - M.XX, yr - M.YY]).astype(np.float32), v, var, np.sqrt(m2).astype(np.float32))
    return out


def frame_rel(clip, r, Rw, cache=None):
    """ref46.frame_rel from the raw cache (+ chained flows where the direct flow is invalid, CHAIN>0)"""
    Ir = clip.img(r)
    l1, l2, nx, ny = M.struct(Ir)
    tex = l1 >= M.P['GMIN']
    bm = M.P['BM']
    if bm > 0: tex[:bm] = False; tex[-bm:] = False; tex[:, :bm] = False; tex[:, -bm:] = False
    CH = chain(clip, r, Rw, cache) if CX['CHAIN'] else {}
    D = []; V = []; S = []; TAU = []; LAG = []; FM = []; NCH = 0
    DISN = np.zeros((H, W), np.float32); BOTHN = np.zeros((H, W), np.float32)   # t50: direct-vs-chained flow disagreement (scale consistency)
    for i, k in enumerate(Rw['ks']):
        k = int(k); fl = Rw['fl'][i].astype(np.float32)
        valid = _valid(fl, Rw['ph'][i], Rw['inb'][i]); fm = np.hypot(fl[..., 0], fl[..., 1]).astype(np.float32)
        L = k - r
        if CX['CHAIN'] and L in CH and abs(L) >= CX['CMIN']:
            cf, cv, cvar, cfm = CH[L]
            use = cv & ~valid
            if CX['CHAIN'] == 3:
                dvar = M.P['SIG0'] ** 2 + (M.P['REL'] * fm) ** 2
                dis = valid & cv & (np.hypot(fl[..., 0] - cf[..., 0], fl[..., 1] - cf[..., 1]) > CX['DISAG'] * np.sqrt(dvar + cvar))
                use |= dis; DISN += dis; BOTHN += valid & cv
            fl = np.where(use[..., None], cf, fl); valid = valid | use; fm = np.where(use, cfm, fm); NCH += int((use & tex).sum())
        Rk, tk = clip.rel(r, k)
        e = M.KH @ Rk.T @ tk; rx = e[0] - M.XX * e[2]; ry = e[1] - M.YY * e[2]
        D.append(fl[..., 0] * nx + fl[..., 1] * ny); V.append(valid & tex); FM.append(fm)
        S.append(rx * nx + ry * ny); TAU.append(clip.T[k] - clip.T[r]); LAG.append(L)
    F = dict(r=r, ks=list(Rw['ks']), D=np.array(D), V=np.array(V), S=np.array(S), tau=np.array(TAU), lag=np.array(LAG), tex=tex,
             FM=np.array(FM), nx=nx, ny=ny, l1=l1, l2=l2, nchain=NCH, disf=DISN / np.maximum(BOTHN, 1), bothn=BOTHN)
    M.rot_correct(F)
    return F


def build_F(clip, r, cache=None, store=True):
    F = frame_rel(clip, r, raw(clip, r, cache, store), cache)
    best = M.fit_pixels(F)
    regs, mv, cand = M.regions(F, best, clip.img(r))
    F['regs'] = [dict(mask=g['mask'], fit=g['fit'], npx=g['npx']) for g in regs]
    F['cand'] = [dict(mask=g['mask'], fit=g['fit'], npx=g['npx']) for g in cand]
    F['zbest'] = best['z']; F['gbest'] = best['g']; F['mv'] = mv
    return F
