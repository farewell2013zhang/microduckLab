"""t56/m56.py TAG FRAMES_TXT TRUTH_NPZ OUT_NPZ [NPX]: T56 measurement (no detector change). Per reference frame r:
T53n flow exactly as the detector builds it (core51.frame_rel, CHAIN=3, SCACHE None, sensor pose45 'e' rotation pre-warp; D0 = normal
flow before the per-lag image rotation fit, D after it; FM = |flow| used in tau) vs the TRUE flow from the twin's true depth (r56) and the
TRUE camera poses (pose45 Rt/Ct):
  f*  = H_e^-1 x_k - x   (true landing point x_k, prewarped with the SAME measured-pose homography H_e as the DIS input -> what DIS should give)
  f*t = H_t^-1 x_k - x   (prewarped with the TRUE rotation: pure translation parallax); f*raw = x_k - x (before any prewarp)
  DIS error e = fl - f* (direct flow, vector) ; e_n = D0 - f*.n (T53n flow incl. chains, normal component)
  pose part of the static residual at true depth: p_rot = (f* - f*t).n, p_tr = f*t.n - mdl_e(rho_true); mdl_e = rho S/(1 + rho Tz) (measured pose)
  r1 = D - mdl_e(rho_true) (after the image rotation fit, as T53n tests)
T53n tau per lag: sqrt(sig_k^2 + (REL FM)^2 + (KAP mdl_e)^2). T53n contradiction flags (con53 rule, neighbour-constrained gain, as t54/build54)
on static px, and the same flag at the true gain (D and D0).
Static px = tested px (tex, >= 4 valid lags), finite true depth, outside the truth mover mask dilated 4 px; NPX random px per frame stored.
Depth edges (true, static; met54 rule) -> pairs A (near side) / B (far side) 3 px across the edge along the inverse-depth gradient; per lag
measured and true parallax gains g = f.rhat/|r| (r = epipolar vector of the measured translation), B's occlusion at k (truth) and B's
measured photo error / direct validity (accretion / deletion observability)."""
import sys, os, time, numpy as np, cv2
N = '/Users/samsung-pc/MicroduckLab/nav_work/nav'
sys.path[:0] = [f'{N}/t54', f'{N}/seg44', f'{N}/t53/e51']
import ref46 as M, core51 as C, mem54 as MM, build54 as B54
C.SCACHE = None; C.CX['CHAIN'] = 3
H, W = M.H, M.W; KH = M.KH; KI = np.linalg.inv(KH)
SL = sorted([-L for L in M.P['LAGS']] + M.P['LAGS']); NL = len(SL)
REL, KAP = M.P['REL'], 0.3
K3 = np.ones((3, 3), np.uint8)
NE = 300   # max edge pairs per frame


def build(clip, r):
    Rw = C.raw(clip, r, None, False)
    M.rot_correct = MM._rc_keep
    try: F = C.frame_rel(clip, r, Rw, None)
    finally: M.rot_correct = MM._RC
    F['sig'] = M.P['SIG0'] + M.P['SIGK'] * np.sqrt(np.abs(np.asarray(F['lag'], np.float32)))
    return Rw, F


def hinv_apply(Hm, u, v):
    Hi = np.linalg.inv(Hm)
    q0 = Hi[0, 0] * u + Hi[0, 1] * v + Hi[0, 2]; q1 = Hi[1, 0] * u + Hi[1, 1] * v + Hi[1, 2]; q2 = Hi[2, 0] * u + Hi[2, 1] * v + Hi[2, 2]
    return q0 / q2, q1 / q2


def truth_land(clipt, r, k, x, y, rho):
    Rk, tk = clipt.rel(r, k)
    X = np.stack([x, y, np.ones_like(x)], 0).astype(np.float64); X = (KI @ X) / np.maximum(rho, 1e-3)[None]
    Xk = Rk @ X + tk[:, None]; z = Xk[2]
    with np.errstate(divide='ignore', invalid='ignore'):
        u = KH[0, 0] * Xk[0] / z + KH[0, 2]; v = KH[1, 1] * Xk[1] / z + KH[1, 2]
    return u, v, z


def edges(inv):
    mx = cv2.dilate(inv, K3); mn = cv2.erode(inv, K3)
    return (mx > 1.5 * np.maximum(mn, 1e-3)) & (mx - mn > 0.1)


def frame(clip, clipt, r, TR, j, npx, rng, full=False):
    Rw, F = build(clip, r)
    rho = TR['inv'][j].astype(np.float32); mv = np.unpackbits(TR['mover'][j], axis=-1)[:, :W].astype(bool)
    ok = np.isfinite(rho)
    mvd = cv2.dilate(mv.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
    V = F['V']; sel = F['tex'] & (V.sum(0) >= 4)
    stat = sel & ok & ~mvd
    te = edges(np.where(ok, rho, 0).astype(np.float32)) & ok
    dedge = cv2.distanceTransform((~te).astype(np.uint8), cv2.DIST_L2, 3)
    YY, XX = np.mgrid[0:H, 0:W]; dbord = np.minimum(np.minimum(XX, W - 1 - XX), np.minimum(YY, H - 1 - YY))
    # T53n contradiction flags on all tested px
    CC = MM.cost(clip, F); rN = B54.constrained_rho(CC, CC['nlo'], CC['nhi']); conN = MM.residual_flags(CC, rN)
    ys, xs = CC['ys'], CC['xs']; rtrue = np.nan_to_num(rho[ys, xs]); conT = MM.residual_flags(CC, np.clip(rtrue, 0, 12.5).astype(np.float32))
    CC0 = dict(CC); CC0['D'] = F['D0'][:, ys, xs].astype(np.float32); conT0 = MM.residual_flags(CC0, np.clip(rtrue, 0, 12.5).astype(np.float32))
    im = lambda v: (lambda z: (z.__setitem__((ys, xs), v), z)[1])(np.zeros((H, W), np.int8))
    CON = im(conN.astype(np.int8)); CONT = im(conT.astype(np.int8)); CONT0 = im(conT0.astype(np.int8)); RN = np.zeros((H, W), np.float32); RN[ys, xs] = rN
    # pixel sample
    py, px = np.nonzero(stat if not full else (sel & ok))
    if not full and len(px) > npx:
        ii = rng.choice(len(px), npx, replace=False); py, px = py[ii], px[ii]
    P = len(px)
    occ = np.unpackbits(TR['occ'][j], axis=-1)[..., :W].astype(bool); onm = np.unpackbits(TR['onmv'][j], axis=-1)[..., :W].astype(bool)
    tlags = list(TR['lags'])
    nxp, nyp = F['nx'][py, px].astype(np.float32), F['ny'][py, px].astype(np.float32); rp = rho[py, px]
    out = dict(px=px.astype(np.int16), py=py.astype(np.int16), rho=rp.astype(np.float16), l1=F['l1'][py, px].astype(np.float16),
               dedge=np.minimum(dedge[py, px], 999).astype(np.float16), dbord=dbord[py, px].astype(np.int16), nx=nxp.astype(np.float16), ny=nyp.astype(np.float16),
               conN=CON[py, px], conT=CONT[py, px], conT0=CONT0[py, px], rN=RN[py, px].astype(np.float16), stat=stat[py, px])
    LF = ['val', 'dval', 'occ', 'onm', 'chn']; FF = ['fsx', 'fsy', 'ftx', 'fty', 'frm', 'ex', 'ey', 'en', 'D0', 'D', 'FM', 'mdl', 'mdlt', 'tau', 'ph']
    for k_ in LF: out[k_] = np.zeros((NL, P), bool)
    for k_ in FF: out[k_] = np.full((NL, P), np.nan, np.float16)
    lagi = {}; per = dict(rot_t=np.full(NL, np.nan), rot_err=np.full(NL, np.nan), tr_t=np.full(NL, np.nan), tr_err=np.full(NL, np.nan), dir_err=np.full(NL, np.nan))
    Tz = MM.tz_of(clip, F)
    for i, k in enumerate(F['ks']):
        k = int(k); L = k - r; li = SL.index(L); lagi[li] = i
        if L not in tlags: continue
        ti = tlags.index(L)
        if not TR['kok'][j, ti]: continue
        fl = Rw['fl'][i].astype(np.float32); dv = C._valid(fl, Rw['ph'][i], Rw['inb'][i])
        Re, te_ = clip.rel(r, k); Rt_, tt_ = clipt.rel(r, k)
        He = KH @ Re @ KI; Ht = KH @ Rt_ @ KI
        u, v, z = truth_land(clipt, r, k, px, py, rp)
        fsx, fsy = hinv_apply(He, u, v); fsx -= px; fsy -= py
        ftx, fty = hinv_apply(Ht, u, v); ftx -= px; fty -= py
        flp = fl[py, px]; D0 = F['D0'][i, py, px]; Dd = F['D'][i, py, px]; FM = F['FM'][i, py, px]; S = F['S'][i, py, px]
        den = 1.0 + rp * Tz[i]; mdl = np.where(den > 0.05, rp * S / np.maximum(den, 0.05), np.nan)
        et = KH @ Rt_.T @ tt_; St = (et[0] - px * et[2]) * nxp + (et[1] - py * et[2]) * nyp; Tzt = float((Rt_.T @ tt_)[2])
        dent = 1.0 + rp * Tzt; mdlt = np.where(dent > 0.05, rp * St / np.maximum(dent, 0.05), np.nan)
        sig = F['sig'][i]
        out['val'][li] = V[i, py, px]; out['dval'][li] = dv[py, px]; out['occ'][li] = occ[ti, py, px]; out['onm'][li] = onm[ti, py, px]
        out['chn'][li] = np.abs(D0 - (flp[:, 0] * nxp + flp[:, 1] * nyp)) > 1e-3
        vals = dict(fsx=fsx, fsy=fsy, ftx=ftx, fty=fty, frm=np.hypot(u - px, v - py), ex=flp[:, 0] - fsx, ey=flp[:, 1] - fsy,
                    en=D0 - (fsx * nxp + fsy * nyp), D0=D0, D=Dd, FM=FM, mdl=mdl, mdlt=mdlt, tau=np.sqrt(sig ** 2 + (REL * FM) ** 2 + (KAP * np.nan_to_num(mdl)) ** 2),
                    ph=Rw['ph'][i][py, px].astype(np.float32))
        for k_, a in vals.items(): out[k_][li] = a.astype(np.float16)
        dR = Re @ Rt_.T; per['rot_err'][li] = np.degrees(np.arccos(np.clip((np.trace(dR) - 1) / 2, -1, 1)))
        per['rot_t'][li] = np.degrees(np.arccos(np.clip((np.trace(Rt_) - 1) / 2, -1, 1)))
        per['tr_t'][li] = np.linalg.norm(tt_); per['tr_err'][li] = np.linalg.norm(te_ - tt_)
        if np.linalg.norm(tt_) > 1e-3 and np.linalg.norm(te_) > 1e-3:
            per['dir_err'][li] = np.degrees(np.arccos(np.clip(te_ @ tt_ / np.linalg.norm(te_) / np.linalg.norm(tt_), -1, 1)))
    out.update({k_: v.astype(np.float32) for k_, v in per.items()})
    out['wt'] = float(clip.Z['wt'][r]); out['we'] = float(clip.Z['we'][r])
    out['nstat'] = int(stat.sum()); out['conN_all'] = int((CON.astype(bool) & stat).sum()); out['conT_all'] = int((CONT.astype(bool) & stat).sum())
    out['conT0_all'] = int((CONT0.astype(bool) & stat).sum())
    # ---- depth edge pairs (goal 3)
    lr = np.log(np.maximum(np.where(ok, rho, 1e-3), 1e-3)).astype(np.float32)
    gx = cv2.Sobel(lr, cv2.CV_32F, 1, 0, ksize=3); gy = cv2.Sobel(lr, cv2.CV_32F, 0, 1, ksize=3)
    ey_, ex_ = np.nonzero(te & ~mvd)
    E = dict(n=0)
    if len(ex_):
        if len(ex_) > NE: ii = rng.choice(len(ex_), NE, replace=False); ey_, ex_ = ey_[ii], ex_[ii]
        gn = np.hypot(gx[ey_, ex_], gy[ey_, ex_]) + 1e-6; ux, uy = gx[ey_, ex_] / gn, gy[ey_, ex_] / gn   # towards larger rho (nearer)
        ax = np.rint(ex_ + 3 * ux).astype(int); ay = np.rint(ey_ + 3 * uy).astype(int); bx = np.rint(ex_ - 3 * ux).astype(int); by = np.rint(ey_ - 3 * uy).astype(int)
        inn = (ax >= 0) & (ax < W) & (ay >= 0) & (ay < H) & (bx >= 0) & (bx < W) & (by >= 0) & (by < H)
        ax, ay, bx, by = [np.where(inn, q, 0) for q in (ax, ay, bx, by)]
        good = inn & ok[ay, ax] & ok[by, bx] & ~mvd[ay, ax] & ~mvd[by, bx] & (rho[ay, ax] > 1.3 * rho[by, bx])
        ax, ay, bx, by = ax[good], ay[good], bx[good], by[good]; ne = len(ax)
        E = dict(n=ne, ax=ax.astype(np.int16), ay=ay.astype(np.int16), bx=bx.astype(np.int16), by=by.astype(np.int16), rA=rho[ay, ax].astype(np.float16),
                 rB=rho[by, bx].astype(np.float16), texA=F['tex'][ay, ax], texB=F['tex'][by, bx])
        for k_ in ('gAm', 'gBm', 'gAt', 'gBt', 'rmag', 'FMA', 'FMB', 'phB', 'phA', 'enA', 'enB', 'fAxm', 'fAym', 'fBxm', 'fBym', 'fAxt', 'fAyt', 'fBxt', 'fByt', 'rx', 'ry'): E[k_] = np.full((NL, ne), np.nan, np.float16)
        for k_ in ('occB', 'occA', 'dvA', 'dvB', 'kok'): E[k_] = np.zeros((NL, ne), bool)
        if ne:
            for li, i in lagi.items():
                L = SL[li]
                if L not in tlags or not TR['kok'][j, tlags.index(L)]: continue
                ti = tlags.index(L); k = r + L
                fl = Rw['fl'][i].astype(np.float32); dv = C._valid(fl, Rw['ph'][i], Rw['inb'][i])
                Re, te_ = clip.rel(r, k); He = KH @ Re @ KI; e = KH @ Re.T @ te_
                for nm, qx, qy in (('A', ax, ay), ('B', bx, by)):
                    u, v, z = truth_land(clipt, r, k, qx, qy, rho[qy, qx]); fx, fy = hinv_apply(He, u, v); fx -= qx; fy -= qy
                    rx = e[0] - qx * e[2]; ry = e[1] - qy * e[2]; rm = np.hypot(rx, ry) + 1e-9
                    mx_, my_ = fl[qy, qx, 0], fl[qy, qx, 1]
                    E['g' + nm + 'm'][li] = ((mx_ * rx + my_ * ry) / rm ** 2).astype(np.float16); E['g' + nm + 't'][li] = ((fx * rx + fy * ry) / rm ** 2).astype(np.float16)
                    E['FM' + nm][li] = np.hypot(mx_, my_).astype(np.float16); E['ph' + nm][li] = Rw['ph'][i][qy, qx]
                    E['occ' + nm][li] = occ[ti, qy, qx]; E['dv' + nm][li] = dv[qy, qx]
                    E['en' + nm][li] = np.hypot(mx_ - fx, my_ - fy).astype(np.float16)
                    E['f' + nm + 'xm'][li] = mx_; E['f' + nm + 'ym'][li] = my_; E['f' + nm + 'xt'][li] = fx; E['f' + nm + 'yt'][li] = fy
                    if nm == 'A': E['rmag'][li] = rm.astype(np.float16); E['rx'][li] = rx; E['ry'][li] = ry
                E['kok'][li] = True
    return out, E, dict(CON=CON, CONT=CONT, RN=RN, stat=stat, te=te, sel=sel, F=F, Rw=Rw, rho=rho, mv=mv)


def main():
    tag, ftxt, tnpz, outp = sys.argv[1:5]; npx = int(sys.argv[5]) if len(sys.argv) > 5 else 800
    TR = np.load(tnpz); TR = {k: TR[k] for k in TR.files}; tf = {int(f): j for j, f in enumerate(TR['frames'])}
    fr = sorted(set(int(x) for x in open(ftxt).read().split()))
    clip = M.Clip(tag, 'e'); clipt = M.Clip(tag, 't'); t0 = time.time()
    rows = []; edg = []
    for n, r in enumerate(fr):
        if r not in tf or not np.isfinite(TR['inv'][tf[r]].astype(np.float32)).any(): continue
        if not (30 <= r < clip.n - 30): continue
        rng = np.random.default_rng(r * 7919 + 13)
        try: o, E, _ = frame(clip, clipt, r, TR, tf[r], npx, rng)
        except Exception as ex: print('fail', r, repr(ex), flush=True); continue
        o['r'] = r; E['r'] = r; rows.append(o); edg.append(E)
        if n % 20 == 0: print(f'{tag} {r} ({n}/{len(fr)}) {time.time() - t0:.0f}s ({1000 * (time.time() - t0) / (n + 1):.0f} ms/frame)', flush=True)
    import pickle
    with open(outp + '.tmp', 'wb') as fh: pickle.dump(dict(tag=tag, SL=SL, rows=rows, edges=edg), fh, protocol=4)
    os.replace(outp + '.tmp', outp)
    print(f'DONE {tag} {len(rows)} frames {time.time() - t0:.0f}s ({1000 * (time.time() - t0) / max(len(fr), 1):.0f} ms/frame)', flush=True)


if __name__ == '__main__':
    main()
