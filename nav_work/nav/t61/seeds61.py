"""t61/seeds61.py: T61 item 1 seed sources (design 055 §107), used by t61/seg61.py behind default-off flags (seg61.PS3 S1 / SB / S2 / S3).
  SB  bounded rhythm gain in the stage-1 per-pixel fit (ref46.fit_pixels copy): dn = a s + b tau with 0 <= a <= SBMAX (a = inverse depth
      in 1/m: 0 = infinity, RHOMAX 12.5 = 8 cm); a free gain absorbed a mover's own motion when s and tau are collinear (diag59 case A).
  S1  contradiction-cluster seeds: connected clusters of the W2b contradiction px of con53.maps (gain bounded 0..RHOMAX + neighbour range)
      -> ref46.regions on them (same region fit / ring test as stage-1 seeds) -> the same fill / verify / contra / NSEED / ban path.
  S2  body without a colour zone: fill_body50 returns None when no colour zone passes; the body is then the seed cluster's own mover px
      plus the colour-edge px inside the seed region that move WITH the mover (pix_lr), closed + filled (shaded / small objects are all edge).
  S3  compensated local change (see change_map / s3_seeds)."""
import os, sys
sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/t53/e51')
import numpy as np, cv2
import ref46 as M, ref47 as Q, ref51 as R9
H, W = M.H, M.W
K5 = np.ones((5, 5), np.uint8); K3 = np.ones((3, 3), np.uint8)
SP = dict(SBMAX=12.5, S2MIN=20, S2CORE=10, S1OV=0.5)


# ------------------------------------------------------------------ SB: bounded gain in fit_pixels
def fit_pixels_bounded(F):
    """ref46.fit_pixels with the rhythm gain a bounded to [0, SBMAX] (constrained 2-parameter weighted LS per pixel: if the free a leaves the
    interval, a is clamped and b refitted alone; se(b) from the 1-parameter fit)"""
    D, V, S, tau, lag = F['D'], F['V'], F['S'], F['tau'], F['lag']
    sig = M.P['SIG0'] + M.P['SIGK'] * np.sqrt(np.abs(lag))
    for j in range(len(lag)):
        v = V[j]
        if v.sum() > 100: sig[j] = max(sig[j], 1.4826 * np.median(np.abs(D[j][v])))
    F['sig'] = sig
    best = dict(z=np.zeros((H, W), np.float32), g=np.zeros((H, W), np.float32), b=np.zeros((H, W), np.float32), n=np.zeros((H, W), np.int16))
    amax = SP['SBMAX']
    for (lo, hi) in M.P['WINS']:
        js = [j for j in range(len(lag)) if lo <= lag[j] <= hi]
        if len(js) < 4: continue
        w = V[js].astype(np.float32) / ((sig[js] ** 2)[:, None, None] + (M.P['REL'] * F['FM'][js]) ** 2)
        t = tau[js][:, None, None].astype(np.float32); s = S[js]; d = D[js]
        Sss = (w * s * s).sum(0); Sst = (w * s * t).sum(0); Stt = (w * t * t).sum(0)
        Sds = (w * d * s).sum(0); Sdt = (w * d * t).sum(0)
        reg = 1e-3 * Sss + 1e-9; Sss2 = Sss + reg; det = Sss2 * Stt - Sst ** 2
        b = (Sss2 * Sdt - Sst * Sds) / np.maximum(det, 1e-12)
        a = (Stt * Sds - Sst * Sdt) / np.maximum(det, 1e-12)
        varb = Sss2 / np.maximum(det, 1e-12)
        out = (a < 0) | (a > amax)
        ac = np.clip(a, 0, amax)
        b = np.where(out, (Sdt - ac * Sst) / np.maximum(Stt, 1e-12), b)
        varb = np.where(out, 1.0 / np.maximum(Stt, 1e-12), varb); a = ac
        res = d - a * s - b * t
        chi = (w * res * res).sum(0); nv = V[js].sum(0)
        dof = np.maximum(nv - np.where(out, 1, 2), 1)
        scale = np.sqrt(np.maximum(chi / dof, 1.0)); se = np.sqrt(varb) * scale
        z = np.abs(b) / np.maximum(se, 1e-6)
        span = np.max(np.abs(t[:, 0, 0])) * np.ones_like(b); g = np.abs(b) * span
        ok = (nv >= max(4, len(js) // 2)) & (Stt > 0)
        z = np.where(ok, z, 0); z = np.where(g >= M.P['D0'], z, 0)
        upd = z > best['z']
        best['z'][upd] = z[upd]; best['g'][upd] = g[upd]; best['b'][upd] = b[upd]; best['n'][upd] = nv[upd]
    return best


# ------------------------------------------------------------------ S1: contradiction-cluster seeds
def con_image(CS):
    im = np.zeros((H, W), bool); im[CS['ys'][CS['con']], CS['xs'][CS['con']]] = True; return im


def con_seeds(F, CS, img, exist):
    """clusters of contradicting px -> seed regions in ref46.regions format (regs + cand, with their window fits); clusters that are
    >= S1OV covered by an existing stage-1 seed region are skipped (already proposed)"""
    con = con_image(CS) & F['tex']
    if con.sum() < M.P['RMIN']: return [], con
    fake = dict(z=np.where(con, 99.0, 0.0).astype(np.float32))
    regs, mv, cand = M.regions(F, fake, img)
    ex = np.zeros((H, W), bool)
    for g in exist: ex |= g['mask']
    out = []
    for kind, L in (('regs', regs), ('cand', cand)):
        for g in L:
            m = g['mask']; c = con & m
            if (c & ex).sum() >= SP['S1OV'] * max(c.sum(), 1): continue
            out.append(dict(kind=kind, mask=m, fit=g['fit'], npx=g['npx'], mv=c))
    return out, con


# ------------------------------------------------------------------ S2: body from the seed cluster when no colour zone passes
def s2_body(F, lab, edge, seed, fit, mvpx):
    """seed's own mover px + colour-edge px inside the seed region that move with the mover (pix_lr vote > LR), closed (5x5) and filled;
    None if too small"""
    P2 = Q.P2
    js = [j for j in range(len(F['lag'])) if fit['win'][0] <= F['lag'][j] <= fit['win'][1]]
    ys, xs = np.nonzero(seed & F['tex'])
    if len(xs) < 5: return None
    c = (xs.mean(), ys.mean()); rad = max(np.sqrt(((xs - c[0]) ** 2 + (ys - c[1]) ** 2).mean()), 1.0)
    py, px, lr, inf = Q.pix_lr(F, seed & F['tex'], js, fit['v'], fit['zoom'], c, rad)
    withm = np.zeros((H, W), bool); agm = np.zeros((H, W), bool)
    withm[py[inf & (lr > P2['LR'])], px[inf & (lr > P2['LR'])]] = True
    agm[py[inf & (lr < -P2['LR'])], px[inf & (lr < -P2['LR'])]] = True
    core = seed & ((mvpx & ~agm) | (edge & withm))
    if core.sum() < SP['S2CORE']: return None
    body = R9.closed_fill(cv2.morphologyEx(core.astype(np.uint8), cv2.MORPH_CLOSE, K5) > 0)
    if body.sum() < SP['S2MIN']: return None
    return body


CUR = dict(mv=None)   # mover px of the seed being filled (S1 seeds: their con px; stage-1 seeds: F['mv'])


def make_fill(orig, enabled):
    """wrapper of ref51.fill_body50: S2 fallback when the zone fill gives no body"""
    def fill(F, lab, edge, seed, fit):
        body, info = orig(F, lab, edge, seed, fit)
        if body is None and enabled():
            mvpx = CUR['mv'] if CUR['mv'] is not None else F['mv']
            b2 = s2_body(F, lab, edge, seed, fit, mvpx)
            if b2 is not None: return b2, (info or []) + [('S2', int(b2.sum()))]
        return body, info
    fill._t61 = True
    return fill


# ------------------------------------------------------------------ S3 / S4: correspondence-based seeds (corr61)
import corr61 as CR
SP.update(S3PRE=10.0, S3MIN=10, S3MAXA=2500, S3FAR=(4, 8, 16, 30), S3NSEED=3, S3SPAN=6, S3LINK=12, S3HOLD=0,
          S4MIN=13, S4PREV=(4, 8), S4TMAX=0.03, S4EDGE=0.5, S4MOV=15, S4THICK=0.3, S4BEFORE=(4, 8), S3THICK=0.5, S4N=8, S4HOLD=3.0, S4HOLDM=0.6, EB=5, SEEC=0.12, SEEK=0.5, SEEN=25, OVX=0.3, BANS=3.0, BANK=0.3)
_PRE = {}


def pre_diff(clip, r, k, J=2):
    """cheap prefilter: colour difference of blurred r to the rotation-prewarped blurred k, min over a +-J window (no parallax): a pixel
    without such a difference cannot fail the full correspondence test (parallax only adds candidate positions)... (approximately: used only
    to select pixels for corr61, which then decides)"""
    key = (clip.tag, r, k)
    if key in _PRE: return _PRE[key]
    Rk, _ = clip.rel(r, k); Hm = M.KH @ Rk @ np.linalg.inv(M.KH)
    ik = cv2.warpPerspective(cv2.blur(clip.img(k).astype(np.float32), (3, 3)), Hm, (W, H), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE)
    ir = cv2.blur(clip.img(r).astype(np.float32), (3, 3)); ker = np.ones((2 * J + 1, 2 * J + 1), np.uint8)
    lo = cv2.erode(ik, ker); hi = cv2.dilate(ik, ker)
    d = np.maximum(np.maximum(lo - ir, ir - hi), 0).max(2)
    _PRE[key] = d
    if len(_PRE) > 64: _PRE.pop(next(iter(_PRE)))
    return d


def _band():
    b = np.zeros((H, W), bool); e = SP['EB']; b[:e] = b[-e:] = True; b[:, :e] = b[:, -e:] = True; return b


def _corr_sub(clip, r, k, m, F):
    ys, xs = np.nonzero(m)
    out = [np.zeros((H, W), bool) for _ in range(3)]
    if not len(xs) or not (0 <= k < clip.n): out[2][ys, xs] = True; return out, {}
    a, b, c, info = CR.corr(clip, r, k, xs, ys, F=F)
    out[0][ys, xs] = a; out[1][ys, xs] = b; out[2][ys, xs] = c
    return out, info


def see_through(CM, m):
    """con53 see-through rule only: interior (eroded 3) textured px visible and static -> background (shadow / light / reflection)"""
    if CM is None or not len(CM['xs']): return False
    er = cv2.erode(m.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
    ii = np.nonzero(er[CM['ys'], CM['xs']])[0]
    if len(ii) < SP['SEEN']: return False
    return float(CM['con'][ii].mean()) <= SP['SEEC'] and float(CM['cons'][ii].mean()) >= SP['SEEK']


def s3_clusters(clip, F, CM, r, log=None):
    """S3 compensated local change at frame r: px whose appearance has NO correspondence (corr61) in r-1 or r-2 AND none in r+1 or r+2
    (the content at r is present only at r: the object at r), minus px whose content RETURNS on both sides at far lags (in-place oscillation:
    plants, sway); compact clusters -> list of dict(mask, n, c)"""
    if r - 2 < 0 or r + 2 >= clip.n: return []
    T = SP['S3PRE']
    pb = (pre_diff(clip, r, r - 1) > T) | (pre_diff(clip, r, r - 2) > T); pa = (pre_diff(clip, r, r + 1) > T) | (pre_diff(clip, r, r + 2) > T)
    cand = pb & pa & ~_band()
    if cand.sum() < SP['S3MIN']: return []
    (m1, f1, _), _ = _corr_sub(clip, r, r - 1, cand, F); (m2, f2, _), _ = _corr_sub(clip, r, r - 2, cand & ~m1, F)
    fb = (f1 | f2) & ~m1 & ~m2
    if fb.sum() < SP['S3MIN']: return []
    (m3, f3, _), _ = _corr_sub(clip, r, r + 1, fb, F); (m4, f4, _), _ = _corr_sub(clip, r, r + 2, fb & ~m3, F)
    chg = fb & (f3 | f4) & ~m3 & ~m4
    if chg.sum() < SP['S3MIN']: return []
    rb = np.zeros((H, W), bool); ra = np.zeros((H, W), bool)
    for L in SP['S3FAR']:
        (mb, _, _), _ = _corr_sub(clip, r, r - L, chg & ~rb, F); rb |= mb
        (ma, _, _), _ = _corr_sub(clip, r, r + L, chg & ~ra, F); ra |= ma
    chg &= ~(rb & ra)
    if chg.sum() < SP['S3MIN']: return []
    n, lab, st, cen = cv2.connectedComponentsWithStats(cv2.dilate(chg.astype(np.uint8), K5), 8)
    out = []
    for i in range(1, n):
        m = lab == i; c = chg & m; nc = int(c.sum())
        if nc < SP['S3MIN'] or st[i, 4] > SP['S3MAXA']: continue
        # a mover cluster is a blob, not a thin sliver along an edge (occlusion / shading slivers of near surfaces): >= S3THICK of its change px
        # survive a 3x3 opening of the closed cluster
        cc = cv2.morphologyEx(c.astype(np.uint8), cv2.MORPH_CLOSE, K3)
        if (cv2.morphologyEx(cc, cv2.MORPH_OPEN, K3).astype(bool) & c).sum() < SP['S3THICK'] * nc:
            if log: log(f'S3 {r} cluster {nc} px thin sliver -> dropped')
            continue
        body = R9.closed_fill(cv2.morphologyEx(c.astype(np.uint8), cv2.MORPH_CLOSE, K5) > 0)
        if see_through(CM, body): 
            if log: log(f'S3 {r} cluster {nc} px see-through -> dropped')
            continue
        out.append(dict(mask=body, n=nc, c=(float(cen[i][0]), float(cen[i][1]))))
    if log and out: log(f"S3 {r} clusters {[o['n'] for o in out]}")
    return out


def s4_blobs(clip, F, CM, r, log=None):
    """S4 'appeared object' at frame r: px with NO correspondence in r-4 AND r-8 (new content: arrived within the last 0.5 s) that HAVE a
    correspondence in every one of r+1 .. r+S4N (present, unchanged, not moving under the static warp); connected blobs >= S4MIN half px;
    unknown (out of view, smear, image border) is never evidence; disocclusion check: the blob must be wider along the epipolar direction
    than the parallax difference between the nearest and farthest neighbour depths (con53 rho of its ring) could uncover -> else unknown."""
    P0 = SP['S4PREV']; N = SP['S4N']
    if r - max(P0) < 0 or r + N >= clip.n: return []
    # camera translation over the test span: with translation, newly visible content may be disocclusion behind a near edge and patches
    # change with perspective -> cannot tell (unknown is not evidence)
    if max(np.linalg.norm(clip.rel(r, g)[1]) for g in (r - max(P0), r + N)) > SP['S4TMAX']: return []
    T = SP['S3PRE']
    cand = np.ones((H, W), bool)
    for L in P0: cand &= pre_diff(clip, r, r - L) > T
    for L in (1, 2, 4):
        if L <= N: cand &= pre_diff(clip, r, r + L) <= T
    cand &= ~_band()
    if cand.sum() < SP['S4MIN']: return []
    for L in P0:
        (m_, f_, _), _ = _corr_sub(clip, r, r - L, cand, F); cand &= f_
        if cand.sum() < SP['S4MIN']: return []
    for L in range(1, N + 1):
        (m_, f_, _), _ = _corr_sub(clip, r, r + L, cand, F); cand &= m_
        if cand.sum() < SP['S4MIN']: return []
    n, lab, st, cen = cv2.connectedComponentsWithStats(cv2.morphologyEx(cand.astype(np.uint8), cv2.MORPH_CLOSE, K3), 8)
    out = []
    Rk, tk = clip.rel(r, r - max(P0)); e = M.KH @ Rk.T @ tk; Tz = float((Rk.T @ tk)[2])
    for i in range(1, n):
        if st[i, 4] < SP['S4MIN']: continue
        m = lab == i; ys, xs = np.nonzero(m); cx, cy = xs.mean(), ys.mean()
        ed = np.array([e[0] - cx * e[2], e[1] - cy * e[2]]); el = np.linalg.norm(ed)
        why = None
        if el > 1e-9:
            ring = (cv2.dilate(m.astype(np.uint8), np.ones((15, 15), np.uint8)) > 0) & ~m
            rr = CM['rho'][ring[CM['ys'], CM['xs']]] if CM is not None and len(CM['xs']) else np.zeros(0)
            rn, rf = (float(rr.max()), float(rr.min())) if len(rr) >= 10 else (CP_RHOMAX(), 0.0)
            par = abs(rn * el / max(1 + rn * Tz, 0.05) - rf * el / max(1 + rf * Tz, 0.05))
            u = ed / el; ext = float((xs * u[0] + ys * u[1]).max() - (xs * u[0] + ys * u[1]).min() + 1)
            if ext <= par + 2: why = f'disocclusion possible (extent {ext:.0f} <= parallax {par:.1f}+2)'
        if why is None and (cv2.erode(m.astype(np.uint8), K3) > 0).sum() < SP['S4THICK'] * m.sum(): why = 'thin sliver (not a blob)'
        if why is None:
            # step change: the content BEFORE the arrival was itself stable (frame r-8 content matched in r-8-4 and r-8-8): flicker / aliasing
            # texture and repeated shading changes are not an arrival
            r0 = r - max(P0); ys_, xs_ = np.nonzero(m)
            for Lb in SP['S4BEFORE']:
                if r0 - Lb < 0: why = 'before-content untestable'; break
                a_, f_, u_, _ = CR.corr(clip, r0, r0 - Lb, xs_, ys_)
                if a_.mean() < 0.6: why = f'content before the arrival not stable (match {a_.mean():.2f} vs r-{max(P0)}-{Lb})'; break
        if why is None and see_through(CM, m): why = 'see-through' 
        if why is None:
            # an arrived object has a silhouette: most of its outline must be a colour edge (soft shading / shadow patches have none)
            bd = m & ~(cv2.erode(m.astype(np.uint8), K3) > 0); l1 = F['l1']
            fe = float((l1[cv2.dilate(bd.astype(np.uint8), K3) > 0] >= Q.P2['ZE']).mean()) if bd.any() else 0.0
            if fe < SP['S4EDGE']: why = f'outline not an image edge ({fe:.2f} < {SP["S4EDGE"]})'

        if why:
            if log: log(f'S4 {r} blob {int(st[i, 4])} px rejected: {why}')
            REJ.append((clip.tag, r, m.copy(), why)); continue
        out.append(dict(mask=R9.closed_fill(m), n=int(st[i, 4]), c=(float(cx), float(cy))))
    if log and out: log(f"S4 {r} blobs {[o['n'] for o in out]}")
    return out


REJ = []   # S4 rejections (tag, frame, mask, reason), for drawings


def CP_RHOMAX(): return CR.CP['RHOMAX']


def _warp(clip, m, f, g):
    R_, _ = clip.rel(f, g); Hm = M.KH @ R_ @ np.linalg.inv(M.KH)
    return cv2.warpPerspective(m.astype(np.uint8), Hm, (W, H), flags=cv2.INTER_NEAREST) > 0


def add_tracks(clip, frames, res, S3C, S4C, log=print):
    """link S3 clusters into objects (>= S3NSEED frames within S3SPAN, rotation-warped centroid within S3LINK + 4 x gap px; output = the
    cluster on its frames, gaps <= 2 frames filled with the warped previous cluster; spot ban: no translation over BANS s -> cut);
    S4 blobs -> held objects (stopped-target hold: kept up to S4HOLD s while >= S4HOLDM of the blob still corresponds to the detection
    frame under the static warp). Clusters / blobs overlapping an existing object's output by >= OVX are not added (already found)."""
    nxt = max(res) + 1 if res else 0
    def taken(f, m):
        if SP['OVX'] <= 0: return False   # final runs: overlap with the main objects is resolved after the run (combo61.py)
        for o in res.values():
            if f in o['track'] and o['start'] <= f <= o['end'] and (o['track'][f] & m).sum() >= SP['OVX'] * m.sum(): return True
        return False
    # S3
    nodes = [(f, i) for f in sorted(S3C) for i, c in enumerate(S3C[f]) if not taken(f, c['mask'])]
    par = {n_: n_ for n_ in nodes}
    def find(a):
        while par[a] != a: par[a] = par[par[a]]; a = par[a]
        return a
    for (f, i) in nodes:
        for (g, j) in nodes:
            if 0 < g - f <= 3:
                w = _warp(clip, S3C[f][i]['mask'], f, g); ys, xs = np.nonzero(w)
                if not len(xs): continue
                cg = S3C[g][j]['c']
                if np.hypot(xs.mean() - cg[0], ys.mean() - cg[1]) <= SP['S3LINK'] + 4 * (g - f): par[find((f, i))] = find((g, j))
    groups = {}
    for n_ in nodes: groups.setdefault(find(n_), []).append(n_)
    for gr in groups.values():
        fs = sorted(set(f for f, _ in gr))
        ok = any(len([g for g in fs if f <= g < f + SP['S3SPAN']]) >= SP['S3NSEED'] for f in fs)
        if not ok: continue
        track = {}
        for f in fs:
            m = np.zeros((H, W), bool)
            for (g, i) in gr:
                if g == f: m |= S3C[g][i]['mask']
            track[f] = m
        for a, b in zip(fs[:-1], fs[1:]):
            if 1 < b - a <= 3:
                for g in range(a + 1, b): track[g] = _warp(clip, track[a], a, g)
        start, end = min(track), max(track)
        # spot ban (spin / in-place rule): no translation over BANS s -> end there
        tl = sorted(track)
        for f in tl:
            gs = [g for g in tl if clip.T[f] - SP['BANS'] - 0.03 <= clip.T[g] <= clip.T[f]]
            if clip.T[f] - clip.T[tl[0]] < SP['BANS'] - 0.03: continue
            sz = np.sqrt(np.median([track[g].sum() for g in gs])); y2, x2 = np.nonzero(track[f]); still = True
            for g in gs:
                w_ = _warp(clip, track[g], g, f); yy, xx = np.nonzero(w_)
                if not len(yy) or np.hypot(xx.mean() - x2.mean(), yy.mean() - y2.mean()) > SP['BANK'] * max(sz, 10): still = False; break
            if still: end = f; log(f'S3 object {nxt}: BAN at {f} (no translation {SP["BANS"]} s)'); break
        res[nxt] = dict(nodes=gr, track=track, ban=None, info={}, seeds=fs, start=start, end=end, t_on=None, t_off=None, ons=[], offs=[], hinge={}, still={}, src='S3')
        log(f'S3 object {nxt}: frames {fs[0]}-{fs[-1]} ({len(fs)} cluster frames) segment {start}-{end}'); nxt += 1
    # S4
    used = set()
    for f in sorted(S4C):
        for i, b in enumerate(S4C[f]):
            if (f, i) in used or taken(f, b['mask']): continue
            # content uncovered by (or belonging to) a detected mover: any main / S3 object within S4MOV px of the blob in f-8..f
            bd_ = cv2.dilate(b['mask'].astype(np.uint8), np.ones((2 * SP['S4MOV'] + 1,) * 2, np.uint8)) > 0; near_mv = None
            for oi_, o in res.items():
                if o.get('src') == 'S4': continue
                for g in range(f - max(SP['S4PREV']), f + 1):
                    if g in o['track'] and o['start'] <= g <= o['end'] and (_warp(clip, o['track'][g], g, f) & bd_).any(): near_mv = (oi_, g); break
                if near_mv: break
            if near_mv:
                log(f"S4 {f} blob {b['n']} px rejected: uncovered by / part of detected mover {near_mv[0]} (frame {near_mv[1]})")
                REJ.append((clip.tag, f, b['mask'].copy(), f'uncovered by / part of a detected mover (obj {near_mv[0]})')); continue
            track = {f: b['mask']}; ys, xs = np.nonzero(b['mask'])
            g = f + 1
            while g <= frames[-1] and clip.T[g] - clip.T[f] <= SP['S4HOLD'] + 1e-6:
                w = _warp(clip, b['mask'], f, g); wy, wx = np.nonzero(w)
                if not len(wx): break
                a_, f_, u_, _ = CR.corr(clip, g, f, wx, wy)
                if a_.mean() < SP['S4HOLDM']: break
                track[g] = w; g += 1
            # later S4 blobs of the same arrival are the same object
            for g2 in S4C:
                if g2 > f:
                    for j, b2 in enumerate(S4C[g2]):
                        if g2 in track and (track[g2] & b2['mask']).sum() >= 0.3 * b2['mask'].sum(): used.add((g2, j))
            res[nxt] = dict(nodes=[(f, i)], track=track, ban=None, info={}, seeds=[f], start=f, end=max(track), t_on=None, t_off=None, ons=[], offs=[], hinge={}, still={}, src='S4')
            log(f'S4 object {nxt}: appeared at {f} ({b["n"]} px), held {f}-{max(track)}'); nxt += 1
    return res
