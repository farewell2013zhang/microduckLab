"""t48/ref48.py: T48 changes on top of ref47 (switches in X; all off = T47 frozen detector).
  BIGZONE  body filling: a zone larger than ZMAXF x seed bbox may still join when its WHOLE informative boundary (anywhere in the
           image, not only near the seed) moves with the seed motion and those moving edges span two directions (a near object's
           face, cut by the image border); huge background zones keep many still edges and stay out.
  TRAJ2    whole-window trajectory test: before / after halves may differ (a start or stop is a hinge, a turn changes direction);
           only a reversal (both halves significant, pointing against each other) or a non-smooth series fails.
  TNONE    trajectory unknown (too few valid lags, e.g. a near target with large flow) is not evidence either way: the other one-body
           tests decide.
  GROUP    seeds of one frame whose filled bodies overlap are merged into one body before verification (two edges of one face).
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, cv2
import ref46 as M, ref47 as Q
H, W = M.H, M.W
X = dict(BIGZONE=0, TRAJ2=0, TNONE=0, GROUP=0, BZW=0.6, BZMIN=12, TCOS2=0.0)
K5 = np.ones((5, 5), np.uint8)


def fill_body(F, lab, edge, seed, fit):
    if not X['BIGZONE']: return Q.fill_body(F, lab, edge, seed, fit)
    P2 = Q.P2
    js = [j for j in range(len(F['lag'])) if fit['win'][0] <= F['lag'][j] <= fit['win'][1]]
    ys, xs = np.nonzero(seed & F['tex'])
    if len(xs) < 5: return None, None
    c = (xs.mean(), ys.mean()); rad = max(np.sqrt(((xs - c[0]) ** 2 + (ys - c[1]) ** 2).mean()), 1.0)
    x0, y0, x1, y1 = xs.min(), ys.min(), xs.max(), ys.max()
    bw, bh = x1 - x0 + 1, y1 - y0 + 1; barea = bw * bh
    roi = np.zeros((H, W), bool)
    roi[max(0, y0 - bh):min(H, y1 + bh + 1), max(0, x0 - bw):min(W, x1 + bw + 1)] = True
    zl = np.unique(lab[roi & (cv2.dilate(seed.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0)]); zl = zl[zl > 0]
    big = [z for z in zl if (lab == z).sum() > P2['ZMAXF'] * barea]
    sel = roi.copy()
    for z in big: sel |= cv2.dilate((lab == z).astype(np.uint8), K5) > 0
    py, px, lr, inf = Q.pix_lr(F, sel & F['tex'], js, fit['v'], fit['zoom'], c, rad)
    withm = np.zeros((H, W), bool); agm = np.zeros((H, W), bool)
    withm[py[inf & (lr > P2['LR'])], px[inf & (lr > P2['LR'])]] = True
    agm[py[inf & (lr < -P2['LR'])], px[inf & (lr < -P2['LR'])]] = True
    body = np.zeros((H, W), bool); info = []
    for z in zl:
        zm = lab == z; a = int(zm.sum())
        bd = (cv2.dilate(zm.astype(np.uint8), K5) > 0) & edge
        nw = int((withm & bd).sum()); na = int((agm & bd).sum())
        if a > P2['ZMAXF'] * barea:
            wy, wx = np.nonzero(withm & bd)
            ok = nw >= X['BZMIN'] and nw >= X['BZW'] * (nw + na)
            if ok:
                nx, ny = F['nx'][wy, wx], F['ny'][wy, wx]
                ev = np.linalg.eigvalsh(np.array([[(nx * nx).sum(), (nx * ny).sum()], [(nx * ny).sum(), (ny * ny).sum()]]))
                ok = ev[0] / max(ev[1], 1e-9) >= M.P['DIRR']
            info.append((int(z), a, nw, na, 'big', ok))
            if ok: body |= zm
            continue
        info.append((int(z), a, nw, na))
        if nw >= P2['ZMIN'] and nw >= P2['ZWITH'] * (nw + na): body |= zm
    if body.sum() == 0: return None, info
    near = cv2.dilate(body.astype(np.uint8), K5) > 0
    body |= near & edge & ~agm
    return Q.closed_fill(body), info


def traj(F, body, lo=-30, hi=30):
    if not X['TRAJ2']: return Q.traj(F, body, lo, hi)
    ys, xs = np.nonzero(body & F['tex']); ring = Q.ring_of(F, body); yr, xr = np.nonzero(ring)
    if len(xs) < 8 or len(xr) < 15: return None
    ser = Q.rel_series(F, body, lo, hi)
    if ser is None or len(ser) < 6: return None
    TT = np.array([s[0] for s in ser]); R = np.array([s[1] for s in ser]); DS = np.array([s[2] for s in ser])
    # r = v_b min(tau,0) + v_a max(tau,0) + alpha ds   (continuous at the reference frame; hinge / turn allowed)
    A = np.zeros((3 * len(TT), 7)); y = R.reshape(-1)
    for c in range(3):
        A[c::3, c] = np.minimum(TT, 0); A[c::3, 3 + c] = np.maximum(TT, 0); A[c::3, 6] = DS[:, c]
    p = np.linalg.lstsq(A, y, rcond=None)[0]; res = y - A @ p
    r2 = 1 - (res ** 2).sum() / max((y ** 2).sum(), 1e-9)
    vb, va = p[:3], p[3:6]
    sb = float(np.abs(np.minimum(TT, 0)).max()); sa = float(np.maximum(TT, 0).max())
    gb = float(max(np.hypot(vb[0], vb[1]), abs(vb[2])) * sb); ga = float(max(np.hypot(va[0], va[1]), abs(va[2])) * sa)
    cos = float(vb @ va / max(np.linalg.norm(vb) * np.linalg.norm(va), 1e-9))
    both = gb >= M.P['D0'] and ga >= M.P['D0']
    out = dict(v=va if ga >= gb else vb, r2=float(r2), g=max(gb, ga), gb=gb, ga=ga, cos=cos, ratio=gb / max(ga, 1e-9), n=len(TT))
    out['ok'] = bool(out['g'] >= M.P['D0'] and r2 >= Q.P2['TR2'] and (not both or cos >= X['TCOS2']))
    return out


def verify(F, body):
    """ref47.verify with the T48 trajectory switches"""
    P2 = Q.P2; out = []; bestf = None
    for (lo, hi) in [(-8, 8), (-16, 16), (-30, 30)]:
        f = Q.body_motion(F, body, lo, hi)
        if f is None: continue
        f['win'] = (lo, hi)
        f['ok'] = bool(f['z'] >= P2['VZ'] and f['g'] >= M.P['D0'] and f['agree'] >= P2['VAGREE'] and f['dirr'] >= M.P['DIRR']
                       and f['grel'] >= max(M.P['D0'], M.P['RFRAC'] * f['g']))
        out.append(f)
        if bestf is None or (f['ok'], f['z']) > (bestf['ok'], bestf['z']): bestf = f
    ok = bestf is not None and bestf['ok']
    if ok:
        fb = Q.body_motion(F, body, -16, -1); fa = Q.body_motion(F, body, 1, 16)
        if fb and fa and fb['z'] >= 3 and fa['z'] >= 3:
            vb = np.array(fb['v'] + [fb['zoom']]); va = np.array(fa['v'] + [fa['zoom']])
            if vb @ va <= 0: ok = False
    vote = dict(w=0, a=0)
    fm = [f for f in out if f['win'] == (-16, 16)]
    if fm:
        f = fm[0]; js = Q.js_of(F, -16, 16)
        _, _, lr, inf = Q.pix_lr(F, body & F['tex'], js, f['v'], f['zoom'], f['c'], f['rad'])
        vote = dict(w=int((inf & (lr > P2['LR'])).sum()), a=int((inf & (lr < -P2['LR'])).sum()))
    allok = len(out) == 3 and all(f['ok'] for f in out)
    tj = traj(F, body)
    tjok = (tj is not None and tj['ok']) or (tj is None and X['TNONE'])
    strict = ok and allok and tjok and vote['w'] >= 10 and vote['a'] <= P2['VAG'] * (vote['w'] + vote['a'])
    return ok, bestf, out, dict(vote=vote, allok=allok, strict=strict, traj=tj)


def frame_bodies(F):
    lab, edge = Q.zones(F); out = []; raw = []
    for kind in ('regs', 'cand'):
        for g in F[kind]:
            body, _ = fill_body(F, lab, edge, g['mask'], g['fit'])
            if body is not None: raw.append((kind, body))
    if X['GROUP'] and len(raw) > 1:
        # merge overlapping filled bodies (same zones reached from two seed edges)
        merged = True
        while merged:
            merged = False
            for i in range(len(raw)):
                for j in range(i + 1, len(raw)):
                    a, b = raw[i][1], raw[j][1]
                    if (a & b).sum() >= 0.3 * min(a.sum(), b.sum()):
                        raw[i] = (raw[i][0] if raw[i][0] == 'regs' else raw[j][0], Q.closed_fill(a | b)); raw.pop(j); merged = True; break
                if merged: break
    for kind, body in raw:
        ok, bf, ws, ex = verify(F, body)
        out.append(dict(kind=kind, body=body, ok=ok, strict=ex['strict'], vw=ex['vote']['w'], va=ex['vote']['a'],
                        z=bf['z'] if bf else 0.0, area=int(body.sum())))
    return out, lab, edge
