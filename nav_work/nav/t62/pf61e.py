"""t61e/pf61e.py = t61d/pf61d.py + FL (below). t61d doc: T61d post-filter of a T61 ALL run (design 055 §110) = t61c/pf61c (copied in t61d/pf61c.py, rules in its docstring) with:
  SB  local noise baseline for the see-through test ST (user 2026-12-27: "这种地面纹理本身噪声很大，看周围大片区域的地面就能对照出来").
      For the judged region at r vs frame k (same registration: rotation warp + ring re-registration offset) the same statistics are
      measured on a large surrounding area of the SAME surface: px within SBR px of the region, outside every candidate region of frame
      r (all objects, dilated 3 px), whose frame-k colour is within SBC (Lab) of some region px colour of frame k and whose local
      texture (5x5 grey std of k) lies within [SBT^-1, SBT] x the region's range. Spread: SBN compact patches (the ne baseline edge px /
      n baseline px nearest to a random baseline centre, i.e. the region's own size) -> pres_b, rr_b (median pm / rm, robust spread
      ps / rs = 1.4826 MAD, so that a few patches falling on an undetected part of the mover itself do not inflate the spread).
        object: pres <= pm - max(SBZ ps, SBDP) AND rr >= rm + max(SBZ rs, SBDR)    (edges clearly lost AND ratio clearly textured;
                SBZ = 1.5, set on dev r3 (r1/r2 used 2)). Dev r4 also accepted 'edges very clearly lost' alone (pres <= pm -
                max(3 ps, 0.4)): +1 probe segment but the s217 8884 S4 near-box blob came back (19 false) -> not used (SBDP2 = 99).
        else surface repeatability too low to separate (pm - 2 ps < SBMIN)         -> unknown ('surface noisy')
        light : pres >= pm - max(ps, SBLP) AND rr <= rm + max(rs, SBLR)            (as repeatable as the unchanged surface)
        else unknown. Too little same surface (< max(3 ne, 30) edge px or < 3 n px) -> SBNB: 'old' = T61c absolute rule, 'unk' = unknown.
  CB  change baseline (S3 / main judged frames that passed): the region's two-sided change fraction (lags 1-2 both sides, as judge) vs
      the same surface's (SB baseline px, same lags, same registration); surface change >= CBMIN (0.15) and region < surface + CBD (0.3)
      -> 'change within the surface noise (unknown)', not kept (noisy carpet texture whose rendered edges do not repeat between frames).
  AP  non-translating S3 objects: if the object's cumulative displacement relative to its ring-registered surroundings stays bounded over its
      life (max |D| <= GL0 + GL1 sqrt(area), >= 3 frame pairs) it is kept only by the appeared-object rule: at its first frame f0 the region
      px have no correspondence in frames f0-4 and f0-8 (rotation warp + ring re-registration + parallax search = parallax and pose error
      allowed) clearly beyond the same surface's own non-correspondence at those lags (region change >= APC and >= baseline + APD, the
      baseline = same-surface px as in SB, change measured the same way), area >= APA half px, and it stayed (bounded over its life).
      Untestable (frames before the clip, region out of view, no baseline) = not proven -> dropped (it is bounded, so there is no motion
      evidence either). A real mover's displacement grows with lag in one direction, so it is not bounded and this rule does not apply.
  VS  main objects (C12 additions) that never overlap a NEW region and whose judged frames all show no two-sided change at lags 1-2 (the
      neutral 'no short-lag change' frames of T61c) are re-judged at lags 4 / 8 on both sides (frames f-4, f-8 and f+4, f+8) on every
      3rd frame: a mover (even a slow one) differs from both sides; a static light edge that a rendering staircase (shadow map) re-draws
      when the camera pose changes differs only on one side of each re-draw step (view-dependent step) and is fixed on the surface in
      between. No two-sided change with a non-light verdict at any sampled frame -> never seen moving -> object dropped.
T61e (design 055 §111) adds:
  FL  flicker / view-dependent toggle test (rule from the coordinator-named s282 9802-9852 S4 shadow-map staircase, 2026-12-27). Judged:
      every S4 object and every S3 object with positive bounded-displacement evidence (P.glued: it does not translate relative to its
      surroundings); translating objects are not judged. At a frame g of the object's life where the object already occupied the same place
      at g-1 (its rotation-warped g-1 mask covers >= FLO of the g mask), its own px change against g-1 (change_frac >= FLC and >= the same
      surface's change + FLB; no baseline = untestable, skipped) and within the next FLJ frames the region (rotation-warped) shows again the
      appearance it had BEFORE the change (change_frac(g+j, g-1) <= FLR, in view) -> the change came and went without any motion = a
      view-dependent re-draw (shadow-map staircase re-quantised by the camera pose) or a flicker -> object dropped. A real appeared object stays
      unchanged after it appeared. Untestable frames are never evidence. Dev history: r1 judged every S3 object with a centroid no-translation
      test: it dropped a translating yard animal (y60c 474-480, dY visit lost) and a probe object (s217 7461), whose region changed and
      returned because the animal moved fast / flapped, and still missed the s281 8166-8168 floor staircase (its region shifts by more than
      half its size per frame) -> r2: occupancy test + only S4 / glued S3. s281 8168 stays open (3-frame S3 object, displacement untestable).
Output only OUT/main1 (MAINFR forced 1). Usage pf61d.py SET TAG [TAG ...]; env OUT, PF (default RR,ST,PX,VD,GL,TC,SB,AP,VS), SBNB."""
import sys, os, glob, pickle, json, time
sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/t62')
os.environ['MAINFR'] = '1'
import common61b as C
import numpy as np, cv2
import pf61c as P
B = P.B; M = C.M; H, W = C.H, C.W; PP = P.PP
PP.update(SBR=24, SBC=10.0, SBT=2.0, SBN=60, SBMIN=0.3, SBDP=0.2, SBDR=0.3, SBLP=0.1, SBLR=0.15, APC=0.5, APD=0.3, APA=13, APU=0.5, FLC=0.5, FLB=0.3, FLR=0.1, FLJ=8, FLO=0.5, FLN=6, CBD=0.3, CBMIN=0.15, SBZ=float(os.environ.get('SBZ', '1.5')), SBDP2=99.0)
TESTS = set(os.environ.get('PF', 'RR,ST,PX,VD,GL,TC,SB,CB,AP,VS,FL').split(','))
P.TESTS.clear(); P.TESTS.update(TESTS); B.TESTS.clear(); B.TESTS.update(TESTS)
SBNB = os.environ.get('SBNB', 'old')
CUR = dict(excl=None)          # union of all candidate regions in the frame being judged (set by the caller)
grad, blur, rot_H, rereg, corr_px = P.grad, B.blur, B.rot_H, B.rereg, B.corr_px
RNG = np.random.default_rng(0)


def lab(im): return cv2.cvtColor(np.clip(im, 0, 255).astype(np.uint8), cv2.COLOR_BGR2LAB).astype(np.float32)


def surface_mask(ik, gk, R, excl_w, inb):
    """same-surface baseline px in the window (frame-k colours/texture registered into r): near the region, outside the candidates"""
    Lk = lab(ik); ls = cv2.blur(gk, (5, 5)); ls = np.sqrt(np.maximum(cv2.blur(gk * gk, (5, 5)) - ls * ls, 0))
    cand = inb & ~excl_w & ~(cv2.dilate(R.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0)
    near = cv2.dilate(R.astype(np.uint8), np.ones((2 * PP['SBR'] + 1,) * 2, np.uint8)) > 0
    cand &= near
    if cand.sum() < 10: return cand
    rc = Lk[R]; rc = rc[np.linspace(0, len(rc) - 1, min(len(rc), 50)).astype(int)]
    cy, cx = np.nonzero(cand); pc = Lk[cy, cx]
    d = np.sqrt(((pc[:, None, :] - rc[None, :, :]) ** 2).sum(2)).min(1)
    tr = ls[R]; lo, hi = np.percentile(tr, 10) / PP['SBT'], np.percentile(tr, 90) * PP['SBT'] + 0.5
    okc = (d <= PP['SBC']) & (ls[cy, cx] >= lo) & (ls[cy, cx] <= hi)
    out = np.zeros_like(cand); out[cy[okc], cx[okc]] = True
    return out


def patch_stats(okmap_e, Ey, Ex, resL, resK, By, Bx, ne, n, rcor, seed=0):
    """SBN compact patches of the baseline: pres over the ne nearest baseline edge px, rr over the n nearest baseline px"""
    pr, rr, rc = [], [], []; RNG = np.random.default_rng(seed)
    for _ in range(PP['SBN']):
        i = RNG.integers(len(Ey)); cy, cx = Ey[i], Ex[i]
        de = (Ey - cy) ** 2 + (Ex - cx) ** 2; sel = np.argsort(de)[:ne]; pr.append(float(okmap_e[sel].mean()))
        db = (By - cy) ** 2 + (Bx - cx) ** 2; sb = np.argsort(db)[:n]
        rr.append(float(np.std(resL[By[sb], Bx[sb]]) / max(np.std(resK[By[sb], Bx[sb]]), 0.02))); rc.append(rcor(resL[By[sb], Bx[sb]], resK[By[sb], Bx[sb]]))
    return np.array(pr), np.array(rr), np.array(rc)


def see_through(clip, r, k, m, off):
    """ST with the local same-surface noise baseline (SB). Returns ('light' | 'object' | 'unknown', info)"""
    if 'SB' not in TESTS: return P.see_through0(clip, r, k, m, off)
    ys, xs = np.nonzero(m)
    if len(xs) < 4: return 'unknown', dict(st='tiny')
    Pd = 3 + PP['SBR'] + 4; y0, y1, x0, x1 = max(ys.min() - Pd, 0), min(ys.max() + Pd + 1, H), max(xs.min() - Pd, 0), min(xs.max() + Pd + 1, W)
    Hm, _, _ = rot_H(clip, r, k)
    yy, xx = np.mgrid[y0:y1, x0:x1].astype(np.float64)
    p = Hm @ np.stack([xx.ravel(), yy.ravel(), np.ones(xx.size)])
    qx = (p[0] / p[2] + off[0]).astype(np.float32).reshape(xx.shape); qy = (p[1] / p[2] + off[1]).astype(np.float32).reshape(xx.shape)
    inb = (qx >= 1) & (qx <= W - 2) & (qy >= 1) & (qy <= H - 2)
    ir = blur(clip.img(r))[y0:y1, x0:x1]; ik = cv2.remap(blur(clip.img(k)), qx, qy, cv2.INTER_LINEAR)
    gr = cv2.cvtColor(ir, cv2.COLOR_BGR2GRAY); gk = cv2.cvtColor(ik, cv2.COLOR_BGR2GRAY)
    R = m[y0:y1, x0:x1] & inb
    if R.sum() < 4: return 'unknown', dict(st='out of view')
    ex = CUR['excl'] if CUR['excl'] is not None else m
    Bm = surface_mask(ik, gk, R, (cv2.dilate(ex.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0)[y0:y1, x0:x1], inb)
    rx, ry = grad(gr); kx, ky = grad(gk); mr = np.hypot(rx, ry); mk = np.hypot(kx, ky)
    Ek = R & (mk >= PP['TE']); ne = int(Ek.sum()); n = int(R.sum()); Eb = Bm & (mk >= PP['TE'])
    lr = np.log(gr + 8); lk = np.log(gk + 8); L = lr - lk
    def resid(Mk_):
        Rf = Mk_.astype(np.float32); den = cv2.blur(Rf, (5, 5)) + 1e-6
        return L - cv2.blur(L * Rf, (5, 5)) / den, lk - cv2.blur(lk * Rf, (5, 5)) / den
    rL, rK = resid(R); rs_ = float(np.std(rL[R])); tex = float(np.std(rK[R]))
    def rcor(a, b): return float(-np.corrcoef(a, b)[0, 1]) if np.std(a) > 1e-6 and np.std(b) > 1e-6 else 0.0
    rc = rcor(rL[R], rK[R])
    info = dict(n=n, ne=ne, tex=round(tex, 3), rres=round(rs_, 3), nb=int(Bm.sum()), nbe=int(Eb.sum()))
    cr = ir / (ir.sum(2, keepdims=True) + 1); ck = ik / (ik.sum(2, keepdims=True) + 1); info['dchr'] = round(float(np.abs(cr - ck).max(2)[R].mean()), 3)
    if ne < max(PP['STNE'], PP['STNF'] * n) or tex < 0.02:
        info['st'] = 'texture-free'; return 'unknown', info
    def kept(E):
        ey, ex_ = np.nonzero(E); ok = np.zeros(len(ey), bool)
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                yy2 = np.clip(ey + dy, 0, gr.shape[0] - 1); xx2 = np.clip(ex_ + dx, 0, gr.shape[1] - 1)
                cs = (rx[yy2, xx2] * kx[ey, ex_] + ry[yy2, xx2] * ky[ey, ex_]) / (mr[yy2, xx2] * mk[ey, ex_] + 1e-6)
                rat = mr[yy2, xx2] / (mk[ey, ex_] + 1e-6)
                ok |= (cs >= PP['STCOS']) & (rat >= 0.2) & (rat <= 5)
        return ok, ey, ex_
    ok, _, _ = kept(Ek); pres = float(ok.mean()); rr = rs_ / max(tex, 0.02)
    info.update(pres=round(pres, 2), rr=round(rr, 2), rc=round(rc, 2))
    if Eb.sum() < max(3 * ne, 30) or Bm.sum() < 3 * n:
        info['sb'] = 'nobase'
        if SBNB == 'unk': info['st'] = 'no same-surface baseline'; return 'unknown', info
        if pres >= PP['STP'] and rr <= PP['STRS']: info['st'] = 'light'; return 'light', info
        if pres < PP['STO'] or rr > PP['STRO']: info['st'] = 'object'; return 'object', info
        info['st'] = 'between'; return 'unknown', info
    okb, Ey, Ex = kept(Eb); bL, bK = resid(Bm); By, Bx = np.nonzero(Bm)
    pr, rb, cb = patch_stats(okb, Ey, Ex, bL, bK, By, Bx, max(ne, PP['STNE']), n, rcor, seed=int(r) * 7919 + int(k))
    rob = lambda v: (float(np.median(v)), float(1.4826 * np.median(np.abs(v - np.median(v)))))   # robust: a few patches on the mover itself
    (pm, ps), (rm, rsd), (cm, csd) = rob(pr), rob(rb), rob(cb)
    info.update(pm=round(pm, 2), ps=round(ps, 2), rm=round(rm, 2), rs=round(rsd, 2), cm=round(cm, 2), cs=round(csd, 2))
    lo = pm - max(PP['SBZ'] * ps, PP['SBDP']); hi = rm + max(PP['SBZ'] * rsd, PP['SBDR'])
    lo2 = pm - max(3 * ps, PP['SBDP2'])
    if pres <= lo and (rr >= hi or pres <= lo2): info['st'] = 'object'; return 'object', info
    if pm - 2 * ps < PP['SBMIN']: info['st'] = 'surface noisy'; return 'unknown', info
    if pres >= pm - max(ps, PP['SBLP']) and rr <= rm + max(rsd, PP['SBLR']): info['st'] = 'light'; return 'light', info
    info['st'] = 'between'; return 'unknown', info


P.see_through0 = P.see_through; P.see_through = see_through


def surface_px_full(clip, r, k, m, off):
    """same-surface baseline px (full-image coords of frame r) for the change baseline (AP)"""
    ys, xs = np.nonzero(m)
    Pd = PP['SBR'] + 4; y0, y1, x0, x1 = max(ys.min() - Pd, 0), min(ys.max() + Pd + 1, H), max(xs.min() - Pd, 0), min(xs.max() + Pd + 1, W)
    Hm, _, _ = rot_H(clip, r, k)
    yy, xx = np.mgrid[y0:y1, x0:x1].astype(np.float64)
    p = Hm @ np.stack([xx.ravel(), yy.ravel(), np.ones(xx.size)])
    qx = (p[0] / p[2] + off[0]).astype(np.float32).reshape(xx.shape); qy = (p[1] / p[2] + off[1]).astype(np.float32).reshape(xx.shape)
    inb = (qx >= 1) & (qx <= W - 2) & (qy >= 1) & (qy <= H - 2)
    ik = cv2.remap(blur(clip.img(k)), qx, qy, cv2.INTER_LINEAR); gk = cv2.cvtColor(ik, cv2.COLOR_BGR2GRAY)
    R = m[y0:y1, x0:x1] & inb
    if R.sum() < 4: return None
    ex = CUR['excl'] if CUR['excl'] is not None else m
    Bm = surface_mask(ik, gk, R, (cv2.dilate(ex.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0)[y0:y1, x0:x1], inb)
    by, bx = np.nonzero(Bm)
    if len(bx) < max(3 * R.sum(), 30): return None
    if len(bx) > 400: s = np.linspace(0, len(bx) - 1, 400).astype(int); by, bx = by[s], bx[s]
    return (bx + x0).astype(np.float32), (by + y0).astype(np.float32)


def change_frac(clip, r, k, xs, ys, m):
    """fraction of px (xs, ys) of frame r with no correspondence in k (rotation + ring re-registration + parallax search), unknown share"""
    off, J, ri = rereg(clip, r, k, m)
    if not ('dx' in ri and (off[0] or off[1]) and ri['rres'] < PP['RRES'] and 0 <= ri['r0'] and ri['rres'] < PP['RRGAIN'] * ri['r0']): off = (0.0, 0.0)
    Bw = int(np.clip(np.round(PP['BW0'] + PP['BW1'] * ri.get('ang', 0)), 1, PP['BWMAX']))
    a, f, u, _ = corr_px(clip, r, k, xs, ys, (0.0, 0.0), Bw)
    if off[0] or off[1]:
        a2, f2, u2, _ = corr_px(clip, r, k, xs, ys, off, J); a = a | a2; f = f & f2; u = u & ~a
    n = max(len(xs), 1); return float((f & ~a).sum() / n), float(u.sum() / n), off


def chg2(clip, r, xs, ys, m, before, after):
    """per px two-sided change as in pf61c.judge (fail at some lag & no match at any lag, on both sides; RR offsets)"""
    def side(lags):
        mt = np.zeros(len(xs), bool); fl = np.zeros(len(xs), bool)
        for k in lags:
            off, J, ri = rereg(clip, r, k, m); Bw = int(np.clip(np.round(PP['BW0'] + PP['BW1'] * ri.get('ang', 0)), 1, PP['BWMAX']))
            a, f, u, _ = corr_px(clip, r, k, xs, ys, (0.0, 0.0), Bw)
            if 'dx' in ri and (off[0] or off[1]) and ri['rres'] < PP['RRES'] and 0 <= ri['r0'] and ri['rres'] < PP['RRGAIN'] * ri['r0']:
                a2, f2, _, _ = corr_px(clip, r, k, xs, ys, off, J); a = a | a2; f = f & f2
            mt |= a; fl |= f
        return fl & ~mt
    return side(before) & side(after)


def change_vs_surface(clip, r, m, before, after):
    """CB: region two-sided change fraction vs the same surface's (baseline px around the region, k = before[-1] colours). (rc, bc|None)"""
    ys, xs = np.nonzero(m); xs = xs.astype(np.float32); ys = ys.astype(np.float32)
    rc = float(chg2(clip, r, xs, ys, m, before, after).mean())
    off, J, ri = rereg(clip, r, before[-1], m)
    if not ('dx' in ri and (off[0] or off[1]) and ri['rres'] < PP['RRES'] and 0 <= ri['r0'] and ri['rres'] < PP['RRGAIN'] * ri['r0']): off = (0.0, 0.0)
    sp = surface_px_full(clip, r, before[-1], m, off)
    if sp is None: return rc, None
    return rc, float(chg2(clip, r, sp[0], sp[1], m, before, after).mean())


def appeared(clip, tr, excl_of):
    """appeared-object rule with the same-surface change baseline. Returns (True/False, info)"""
    f0 = min(tr); m0 = tr[f0]; info = dict(f0=f0, area=int(m0.sum()))
    if m0.sum() < PP['APA']: info['ap'] = 'too small'; return False, info
    ys, xs = np.nonzero(m0); xs = xs.astype(np.float32); ys = ys.astype(np.float32)
    CUR['excl'] = excl_of(f0)
    for L in (4, 8):
        k = f0 - L
        if k < 0: info['ap'] = f'no frame f0-{L} (untestable)'; return False, info
        rc, ru, off = change_frac(clip, f0, k, xs, ys, m0)
        if ru >= PP['APU']: info['ap'] = f'out of view at f0-{L} (untestable)'; return False, info
        sp = surface_px_full(clip, f0, k, m0, off)
        if sp is None: info['ap'] = f'no same-surface baseline at f0-{L} (untestable)'; return False, info
        bc, bu, _ = change_frac(clip, f0, k, sp[0], sp[1], m0)
        info[f'L{L}'] = dict(rc=round(rc, 2), bc=round(bc, 2))
        if not (rc >= PP['APC'] and rc >= bc + PP['APD']): info['ap'] = f'corresponds at f0-{L} like its surface'; return False, info
    info['ap'] = 'appeared'; return True, info


def flicker(clip, tr, excl_of):
    """FL toggle test (see the docstring). Returns (True/False, info)"""
    fs = sorted(tr); ev = 0; info = dict(tested=0)
    def cen(m): ys, xs = np.nonzero(m); return np.array([xs.mean(), ys.mean()]) if len(xs) else None
    for g in fs[1:]:
        if g - 1 < 0 or g + 1 >= clip.n: continue
        m = tr[g]; A = int(m.sum())
        if A < 4: continue
        if g - 1 not in tr or (C.warp(clip, tr[g - 1], g - 1, g) & m).sum() < PP['FLO'] * A: continue   # the object was there before the change
        ys, xs = np.nonzero(m); xs = xs.astype(np.float32); ys = ys.astype(np.float32); CUR['excl'] = excl_of(g)
        rc, ru, off = change_frac(clip, g, g - 1, xs, ys, m); info['tested'] += 1
        if ru >= 0.5 or rc < PP['FLC']: continue
        sp = surface_px_full(clip, g, g - 1, m, off)
        if sp is None: continue
        bc = change_frac(clip, g, g - 1, sp[0], sp[1], m)[0]
        if rc < bc + PP['FLB']: continue
        ev += 1
        for j in range(1, PP['FLJ'] + 1):
            if g + j >= clip.n: break
            mj = C.warp(clip, m, g, g + j); yj, xj = np.nonzero(mj)
            if len(xj) < 4: continue
            rb, ub, _ = change_frac(clip, g + j, g - 1, xj.astype(np.float32), yj.astype(np.float32), mj)
            if ub < 0.5 and rb <= PP['FLR']:
                info.update(g=int(g), rc=round(rc, 2), bc=round(bc, 2), back=int(g + j), rb=round(rb, 2)); return True, info
        if ev >= PP['FLN']: break
    info['events'] = ev; return False, info


# ---- t62 TCB (env TCB=1, dev round 3): border / close-up aware coherent-translation test. P.coherent compares the whole warped region by
# its centroid; an object cut by the image border (or a close-up one partly out of view) changes its visible shape, so the centroid shift is
# biased and the IoU after the shift drops below CIOU -> 'no coherent translation' although it translates. TCB re-tests ONLY objects that touch
# the border band (TCBB px) or are >= TCBA px: the shift d is searched (integer, +-TCBS px around the centroid shift) maximising the IoU of the
# two masks restricted to the zone valid in BOTH frames (>= TCBB + |d| px from the border, inside the warped frame-a view); then the same rule
# as P.coherent: both pairs IoU >= CIOU, visible-area ratio 0.5..2, |d1 + d2| >= CT and d1 . d2 > 0. Untestable pairs = no evidence.
PP.update(TCBB=4, TCBA=int(os.environ.get('TCBA', '5000')), TCBS=6)
TCB = os.environ.get('TCB', '0') == '1'
def _rd_border(clip, a, ma, b, mb, cache):
    key = ('B', a, b)
    if key in cache: return cache[key]
    Hm, _, _ = P.rot_H(clip, b, a)
    off, J, ri = P.rereg(clip, b, a, mb)
    if not ('dx' in ri and (off[0] or off[1]) and ri['rres'] < PP['RRES'] and 0 <= ri['r0'] and ri['rres'] < PP['RRGAIN'] * ri['r0']): off = (0.0, 0.0)
    Mt = np.float32([[1, 0, -off[0]], [0, 1, -off[1]]])
    def wp(m):
        w = cv2.warpPerspective(m.astype(np.uint8), Hm, (W, H), flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP)
        return cv2.warpAffine(w, Mt, (W, H), flags=cv2.INTER_NEAREST) > 0
    wa = wp(ma); va = wp(np.ones((H, W), bool))
    ca, cb = P.centroid(wa), P.centroid(mb)
    if ca is None or cb is None: cache[key] = None; return None
    d0 = np.round(cb - ca).astype(int); S = PP['TCBS']; best = None
    ys, xs = np.nonzero(wa | mb); y0, y1, x0, x1 = ys.min(), ys.max(), xs.min(), xs.max()
    for dy in range(d0[1] - S, d0[1] + S + 1):
        for dx in range(d0[0] - S, d0[0] + S + 1):
            Ms = np.float32([[1, 0, dx], [0, 1, dy]])
            ws = cv2.warpAffine(wa.astype(np.uint8), Ms, (W, H), flags=cv2.INTER_NEAREST) > 0
            vs = cv2.warpAffine(va.astype(np.uint8), Ms, (W, H), flags=cv2.INTER_NEAREST) > 0
            bb = PP['TCBB'] + max(abs(dx), abs(dy)); V = va & vs
            V[:bb] = False; V[-bb:] = False; V[:, :bb] = False; V[:, -bb:] = False
            A_, B_ = ws & V, mb & V; u = (A_ | B_).sum()
            if u < 20: continue
            iou = float((A_ & B_).sum() / u)
            if best is None or iou > best[1]: best = (np.array([dx, dy], float), iou, float(B_.sum() / max(A_.sum(), 1)))
    cache[key] = best; return best
def coherent_b(clip, tr, f, cache):
    if P.coherent(clip, tr, f, cache): return True, 'tc'
    if not TCB: return False, ''
    m = tr[f]; bb = PP['TCBB']
    border = m[:bb].any() or m[-bb:].any() or m[:, :bb].any() or m[:, -bb:].any()
    if not (border or m.sum() >= PP['TCBA']): return False, 'notb'
    dbg = []
    for w in ((f - 2, f - 1, f), (f - 1, f, f + 1), (f, f + 1, f + 2)):
        if not all(g in tr for g in w): continue
        r1 = _rd_border(clip, w[0], tr[w[0]], w[1], tr[w[1]], cache); r2 = _rd_border(clip, w[1], tr[w[1]], w[2], tr[w[2]], cache)
        if r1 is None or r2 is None: dbg.append('none'); continue
        dbg.append(f"{r1[0].tolist()},{r1[1]:.2f},{r1[2]:.2f};{r2[0].tolist()},{r2[1]:.2f},{r2[2]:.2f}")
        if not all(0.5 <= q[2] <= 2.0 and q[1] >= PP['CIOU'] for q in (r1, r2)): continue
        D = r1[0] + r2[0]
        if np.linalg.norm(D) >= PP['CT'] and float(r1[0] @ r2[0]) > 0: return True, 'tcb'
    return False, 'tcbfail ' + ' | '.join(dbg)


def evaluate_object(clip, oi, src, tr, J, judge_frames, mode, excl_of, newov_any):
    """pf61c.evaluate_object + AP (S3) and VS (main). excl_of(f) = union of all candidate regions in frame f."""
    def judge_frames_with_excl(fs, fn):
        for f in fs:
            CUR['excl'] = excl_of(f); yield f, fn(f)
    j0 = len(J); kept = {}; recs = []; cache = {}
    def jf(f):
        if mode == 'S4': return P.judge(clip, f, tr[f], (f - 4, f - 8), (), need_both=True)
        if f - 2 < 0 or f + 2 >= clip.n: return None
        return P.judge(clip, f, tr[f], (f - 1, f - 2), (f + 1, f + 2))
    for f, res in judge_frames_with_excl(judge_frames, jf):
        if res is None: continue
        ok, why, inf = res
        if ok and 'CB' in TESTS and mode != 'S4':
            rc, bc = change_vs_surface(clip, f, tr[f], (f - 1, f - 2), (f + 1, f + 2)); inf.update(cb_rc=round(rc, 2), cb_bc=None if bc is None else round(bc, 2))
            if bc is not None and bc >= PP['CBMIN'] and rc < bc + PP['CBD']: ok, why = False, 'change within the surface noise (unknown)'
        if ok and why == 'kept-unknown' and 'TC' in TESTS:
            okc, how = coherent_b(clip, tr, f, cache)
            if not okc: ok, why = False, 'unknown see-through, no coherent translation (light artefact?)'; inf.update({'tcb': how} if TCB else {})
            else: why = 'kept (unknown see-through + coherent translation)' + (' [TCB border/close-up]' if how == 'tcb' else '')
        rec = dict(tag=clip.tag, obj=oi, src=src, f=f, keep=ok, why=why, info=inf); J.append(rec)
        if mode == 'main' and why == P.NOCHG: continue
        recs.append(rec)
        if ok: kept[f] = True
    nj = len(recs)
    if nj == 0 and mode != 'main': return None
    drop = None
    if 'GL' in TESTS and (any(any(s in r['why'] for s in P.STATIC_WHY) for r in recs) or not kept):
        g, gi = P.glued(clip, tr, cache)
        if g: drop = 'glued to static structure ' + json.dumps(gi)
    if drop is None and 'PX' in TESTS:
        wg, wi = P.width_grows(clip, recs)
        if wg: drop = 'disocclusion sliver: width grows with camera translation ' + json.dumps(wi)
    if drop is None and nj and len(kept) < PP['KEEPFR'] * nj: drop = f'kept fraction {len(kept)}/{nj}'
    if mode == 'main' and nj == 0 and drop is None:
        if 'VS' in TESTS and not newov_any:
            fs = sorted(tr); seen = False; ns = 0
            for f in fs[::3]:
                if f - 8 < 0 or f + 8 >= clip.n: continue
                CUR['excl'] = excl_of(f); ns += 1
                ok, why, inf = P.judge(clip, f, tr[f], (f - 4, f - 8), (f + 4, f + 8))
                J.append(dict(tag=clip.tag, obj=oi, src=src, f=f, keep=ok, why='VS lag4/8 ' + why, info=inf))
                if ok: seen = True; break
            if ns and not seen: drop = f'never seen moving (no two-sided change at lag 1-2 or 4/8 on {ns} sampled frames): view-dependent step / static'
            J.append(dict(tag=clip.tag, obj=oi, src=src, f=-1, keep=drop is None, why=drop or 'VS object kept', info=dict(nj=0, ns=ns)))
            return set() if drop else None
        return None
    if mode == 'S3' and drop is None:
        kf = sorted(kept); good = [f for f in kf if len([g for g in kf if f <= g < f + PP['S3SPAN']]) >= PP['S3NSEED']]
        if not good: drop = 'too few kept frames in span'
    if mode == 'S3' and drop is None and 'AP' in TESTS:
        g, gi = P.glued(clip, tr, cache)
        J.append(dict(tag=clip.tag, obj=oi, src=src, f=-3, keep=not g, why='GL ' + str(g) + ' ' + json.dumps(gi), info={}))
        if g:
            ap, ai = appeared(clip, tr, excl_of)
            J.append(dict(tag=clip.tag, obj=oi, src=src, f=-2, keep=ap, why='AP ' + json.dumps(gi) + ' ' + json.dumps(ai, default=float), info={}))
            if not ap: drop = 'non-translating (bounded displacement ' + json.dumps(gi) + ') and not an appeared object: ' + ai.get('ap', '') + ' ' + json.dumps({q: v for q, v in ai.items() if q.startswith('L')})
    if mode == 'S4' and drop is None:
        f0 = judge_frames[0]; rec = recs[0]
        if 'VD' in TESTS and rec['keep']:
            fe = max(tr); full = clip.T[fe] - clip.T[f0] >= PP['S4HOLD'] - 0.07
            mv = max(np.linalg.norm(clip.rel(f0, g)[1]) for g in range(f0, min(fe + 2, clip.n)))
            rot = max(np.degrees(np.arccos(np.clip((np.trace(clip.rel(f0, g)[0]) - 1) / 2, -1, 1))) for g in range(f0, min(fe + 2, clip.n)))
            if not full and (mv >= PP['VDT'] or rot >= PP['VDR']): drop = 'view dependent (hold ended while the camera moved)'
        if drop is None and not rec['keep']: drop = 'first frame rejected'
    if drop is None and 'FL' in TESTS and (mode == 'S4' or (mode == 'S3' and P.glued(clip, tr, cache)[0])):
        fl, fli = flicker(clip, tr, excl_of)
        J.append(dict(tag=clip.tag, obj=oi, src=src, f=-4, keep=not fl, why='FL ' + json.dumps(fli), info={}))
        if fl: drop = 'flicker / view-dependent re-draw: changed and returned to its old appearance without moving ' + json.dumps(fli)
    J.append(dict(tag=clip.tag, obj=oi, src=src, f=-1, keep=drop is None, why=drop or 'object kept', info=dict(nj=nj, nkept=len(kept))))
    if drop is not None: return set()
    if mode == 'S4': return set(tr)
    if mode == 'main':
        rej = {r['f'] for r in recs if not r['keep']}
        return set(tr) - rej
    out = set(kept); kf = sorted(kept)
    for a, b in zip(kf[:-1], kf[1:]):
        for g in range(a + 1, b):
            if g in tr and not (2 <= g < clip.n - 2) and b - a <= 3: out.add(g)
    return out


def main():
    st, tags = sys.argv[1], sys.argv[2:]
    out = os.environ['OUT']; os.makedirs(f'{out}/main1', exist_ok=True)
    for tag in tags:
        clip = C.clip_of(st, tag); Jl = []; t0 = time.time(); nreg = 0; NR = P.newregs(st, tag); tmain = 0.0
        for fn in C.chunk_files(st, tag)[:int(os.environ.get('NCHUNK', 10 ** 6))]:
            A = pickle.load(open(fn, 'rb')); src = C.objsrc(A)
            tracks = {}; EX = {}
            for f, v in A['frames'].items():
                for oi, p in v:
                    u = C.up(p); tracks.setdefault(oi, {})[f] = u
                    EX[f] = EX.get(f, np.zeros((H, W), bool)) | u
            excl_of = lambda f: EX.get(f, np.zeros((H, W), bool))
            keep1 = {}
            for oi, tr in tracks.items():
                nreg += len(tr)
                if oi in src:
                    fs = sorted(tr) if src[oi] == 'S3' else [min(tr)]
                    k = evaluate_object(clip, oi, src[oi], tr, Jl, fs, src[oi], excl_of, False); keep1[oi] = set(tr) if k is None else k
                else:
                    t1 = time.time()
                    jf = [f for f in sorted(tr) if not ((tr[f] & NR.get(f, np.zeros((H, W), bool))).sum() >= PP['MAINOV'] * tr[f].sum())]
                    k = evaluate_object(clip, oi, 'main', tr, Jl, jf, 'main', excl_of, len(jf) < len(tr)) if jf else None
                    keep1[oi] = set(tr) if k is None else (k | (set(tr) - set(jf)))
                    tmain += time.time() - t1
            fr = {f: [(oi, p) for oi, p in v if f in keep1[oi]] for f, v in A['frames'].items()}
            Bd = dict(A); Bd['frames'] = fr; Bd['pf61e'] = sorted(TESTS) + ['main1', f'SBNB={SBNB}']
            pickle.dump(Bd, open(f'{out}/main1/{os.path.basename(fn)}', 'wb'))
        with open(f'{out}/judge_{tag}.jsonl', 'w') as fh:
            for j in Jl: fh.write(json.dumps(j, default=float) + '\n')
        dt = time.time() - t0
        print(f'{tag} regions {nreg} judged {len(Jl)} kept {sum(j["keep"] for j in Jl)} time {dt:.0f} s (main {tmain:.0f} s) frames {clip.n}', flush=True)
        with open(f'{out}/time_{tag}.txt', 'w') as fh: fh.write(f'{dt:.2f} {nreg} {len(Jl)} {tmain:.2f} {clip.n}\n')


if __name__ == '__main__':
    main()
