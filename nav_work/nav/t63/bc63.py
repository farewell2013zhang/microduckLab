"""t63/bc63.py: T63 boundary-checked whole-object body (design 055 §113). Flag seg63.PS3['BC'] (default 0).
A body's outline is walked in segments of SEGL px. For every segment the textured px just inside (dist <= BIN) and just outside
(BOUT0 <= dist <= BOUT1, beyond the ~half DIS patch over which a moving edge's flow bleeds outward) are tested with the per-pixel likelihood ratio of ref47.pix_lr (moving with the body's window fit vs still,
each px's own parallax gain free; same noise model as verify):
  (a) BOUNDARY: outside decisive px mostly still (>= SF) and inside not against the body   -> verified boundary
  (b) INCOMPLETE: outside decisive px mostly move with the body (>= WF)                    -> grow across this segment
  (c) UNKNOWN: too few decisive px outside (< NMIN)                                         -> neither ring nor evidence
Growth (b): colour zones touching the incomplete segment join only on their OWN evidence (their px + bounding edge px, minus a band
next to the current body: a shared edge transfers no motion), with-fraction >= ZW; edge px with lr > LR join; closed + zone-filled;
refit + re-check, at most ITER rounds, area <= AMAX x the start area. Colour (zones / edges) only proposes, motion decides.
Merge: two bodies of a frame (gap <= MGAP) join only if their textured px fit ONE translation + zoom with growth se <= MSE x the better
single se (and no worse chi / dof than MCHI x), the closed union has >= MINB verified boundary segments, no incomplete segment
left and at most SIN of its decisive interior px still.
A checked body is rejected if > SIN of its decisive interior px are still or (grown) < OWF of the start body's decisive px move with it.
Ring for verify (grel, metrics, traj) = ring px whose nearest outline segment is a verified boundary (if >= RMIN px; else the full ring)."""
import numpy as np, cv2
import ref46 as M, ref47 as Q, ref51 as R9

H, W = M.H, M.W
BCP = dict(SEGL=8, BIN=3, BOUT0=5, BOUT1=10, NMIN=5, WF=0.6, SF=0.6, ITER=3, AMAX=8.0, ZCAP=3.0, ZW=0.6, ZN=4, ZBAND=5, GR=7,
           MGAP=6, MGK=1.0, MSE=0.7, MCHI=1.5, MINB=3, SIN=0.25, OWF=0.6, GVER=1, RMIN=30, RIN=4, RWS=(12, 18, 24), CONMIN=10, AMIN=30, WIN=(-16, 16))
K5 = np.ones((5, 5), np.uint8)


def kern(r): return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))


def fit_of(F, body):
    js = Q.js_of(F, *BCP['WIN'])
    if len(js) < 3: return None, js
    return Q.gfit(F, body & F['tex'], js), js


def outline(body):
    """segment id per outline px (-1 elsewhere), nearest-segment map and distance to the outline for every px"""
    cs, _ = cv2.findContours(body.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    seg = np.full((H, W), -1, np.int32); k = 0
    for c in cs:
        c = c[:, 0, :]; n = len(c); ns = max(1, int(round(n / BCP['SEGL'])))
        seg[c[:, 1], c[:, 0]] = (np.arange(n) * ns // n) + k; k += ns
    src = (seg < 0).astype(np.uint8)
    dist, lbl = cv2.distanceTransformWithLabels(src, cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
    mp = np.full(int(lbl.max()) + 1, -1, np.int32); on = seg >= 0; mp[lbl[on]] = seg[on]
    return seg, mp[lbl], dist, k


def lr_of(F, sel, f, js):
    if not sel.any():
        e = np.zeros(0, int); return e, e, np.zeros(0, bool), np.zeros(0, bool)
    ys, xs, lr, inf = Q.pix_lr(F, sel, js, f['v'], f['zoom'], f['c'], f['rad'])
    LR = Q.P2['LR']
    return ys, xs, inf & (lr > LR), inf & (lr < -LR)


def classify(F, body, f, js):
    seg, segmap, dist, ns = outline(body)
    tex = F['tex']
    inb = body & (dist <= BCP['BIN']) & tex
    outb = ~body & (dist >= BCP['BOUT0']) & (dist <= BCP['BOUT1']) & tex
    ys, xs, w, a = lr_of(F, inb | outb, f, js)
    sid = segmap[ys, xs]; isin = body[ys, xs]; ok = sid >= 0; sid = np.where(ok, sid, 0)
    cnt = {}
    for nm, m in (('iw', w & isin), ('ia', a & isin), ('ow', w & ~isin), ('oa', a & ~isin)):
        cnt[nm] = np.bincount(sid[m & ok], minlength=ns)
    cls = np.full(ns, 'c', '<U1')
    od = cnt['ow'] + cnt['oa']; idn = cnt['iw'] + cnt['ia']
    for s in range(ns):
        if od[s] < BCP['NMIN']: continue
        if cnt['ow'][s] >= BCP['WF'] * od[s]: cls[s] = 'b'
        elif cnt['oa'][s] >= BCP['SF'] * od[s] and not (idn[s] >= BCP['NMIN'] and cnt['ia'][s] > cnt['iw'][s]): cls[s] = 'a'
    return dict(cls=cls, segmap=segmap, dist=dist, seg=seg, cnt=cnt, ns=ns)


def grow_once(F, lab, edge, body, f, js, C):
    inc = np.nonzero(C['cls'] == 'b')[0]
    if not len(inc): return body, 0
    near = ~body & (C['dist'] <= BCP['GR']) & np.isin(C['segmap'], inc)
    bandb = cv2.dilate(body.astype(np.uint8), kern(BCP['ZBAND'])) > 0
    add = np.zeros((H, W), bool); area = int(body.sum()); nj = 0
    for z in np.unique(lab[near]):
        if z == 0: continue
        zm = lab == z; a = int(zm.sum())
        if a > BCP['ZCAP'] * area: continue
        ev = (zm | ((cv2.dilate(zm.astype(np.uint8), K5) > 0) & edge)) & F['tex'] & ~bandb
        if ev.sum() < BCP['ZN']: continue
        _, _, w, ag = lr_of(F, ev, f, js); nw, na = int(w.sum()), int(ag.sum())
        if nw >= BCP['ZN'] and nw >= BCP['ZW'] * (nw + na): add |= zm; nj += 1
    ys, xs, w, ag = lr_of(F, near & edge & F['tex'], f, js)
    ew = np.zeros((H, W), bool); ew[ys[w], xs[w]] = True
    if ew.sum(): add |= ew; nj += 1
    if not nj: return body, 0
    new = R9.zfill(cv2.morphologyEx((body | add).astype(np.uint8), cv2.MORPH_CLOSE, K5) > 0, lab)
    return new, nj


def check(F, lab, edge, body, log=None):
    """boundary-checked body: returns (body2, ringmask or None, info) or None if no fit"""
    a0 = int(body.sum()); b = body; f, js = fit_of(F, b)
    if f is None: return None
    C = classify(F, b, f, js); it = 0; hist = []
    while it < BCP['ITER'] and (C['cls'] == 'b').any():
        b2, nj = grow_once(F, lab, edge, b, f, js, C)
        if not nj or b2.sum() <= b.sum() or b2.sum() > BCP['AMAX'] * a0: break
        f2, js = fit_of(F, b2)
        if f2 is None: break
        b, f = b2, f2; C = classify(F, b, f, js); it += 1; hist.append(int(b.sum()))
    R = dict(body=b, fit=f, C=C, it=it, hist=hist, n=dict(a=int((C['cls'] == 'a').sum()), b=int((C['cls'] == 'b').sum()), c=int((C['cls'] == 'c').sum())), bad=None)
    # the checked body must still be ONE mover: few decisive interior px still, and (if grown) the start body moves with the grown one
    R['si'] = si = static_inside(F, b, f, js)
    if si > BCP['SIN']: R['bad'] = f'static inside {si:.2f}'
    elif it:
        _, _, w, a = lr_of(F, body & F['tex'], f, js); n = int(w.sum() + a.sum())
        if n >= BCP['NMIN'] and w.sum() < BCP['OWF'] * n: R['bad'] = f'start body not with grown ({int(w.sum())}/{n})'
        # r2: growth is kept only if the grown outline is verified (>= MINB boundary segments, none incomplete, verified >= unknown)
        elif BCP['GVER'] and not (R['n']['a'] >= BCP['MINB'] and R['n']['b'] == 0 and R['n']['a'] >= R['n']['c']): R['bad'] = f"grown outline not verified {R['n']}"

    return R


_ring0 = Q.ring_of
CURR = dict(body=None, mask=None)


def ring_mask(F, R):
    """textured px outside verified boundary segments (nearest outline segment = 'a'), band RIN..RW, RW widened (RWS) until >= RMIN px"""
    C = R['C']; good = np.nonzero(C['cls'] == 'a')[0]
    if not len(good): return None
    sec = np.isin(C['segmap'], good) & ~R['body'] & F['tex'] & (C['dist'] > BCP['RIN'])
    for rw in BCP['RWS']:
        m = sec & (C['dist'] <= rw)
        if m.sum() >= BCP['RMIN']: return m
    return None


def ring_of_bc(F, m):
    if CURR['body'] is not None and m.shape == CURR['body'].shape and np.array_equal(m, CURR['body']): return CURR['mask']
    return _ring0(F, m)


def verify_bc(F, R):
    """ref51.verify of the checked body with the restricted ring"""
    rm = ring_mask(F, R)
    if rm is None: return R9.verify(F, R['body']) + (False,)
    CURR['body'] = R['body']; CURR['mask'] = rm; Q.ring_of = ring_of_bc
    try: return R9.verify(F, R['body']) + (True,)
    finally: Q.ring_of = _ring0; CURR['body'] = None; CURR['mask'] = None


def static_inside(F, body, f, js):
    er = (cv2.erode(body.astype(np.uint8), kern(BCP['BIN'] + 1)) > 0) & F['tex']
    if er.sum() < BCP['NMIN']: return 0.0
    _, _, w, a = lr_of(F, er, f, js); n = int(w.sum() + a.sum())
    return float(a.sum() / n) if n >= BCP['NMIN'] else 0.0


def merge_ok(F, lab, edge, b1, b2, log=None):
    """positive merge evidence for two bodies (see docstring). Returns checked result dict or None"""
    gap = int(round(max(BCP['MGAP'], BCP['MGK'] * 1.128 * np.sqrt(b1.sum() + b2.sum()))))
    g = cv2.dilate(b1.astype(np.uint8), kern(gap)) > 0
    if not (g & b2).any(): return None
    f1, js = fit_of(F, b1); f2, _ = fit_of(F, b2); U = b1 | b2; fu, _ = fit_of(F, U)
    if fu is None or f1 is None or f2 is None: return None
    se1 = min(f1['gse'], f2['gse'])
    why = f"se {f1['gse']:.1f}/{f2['gse']:.1f} -> {fu['gse']:.1f} sc2 {f1['sc2']:.2f}/{f2['sc2']:.2f} -> {fu['sc2']:.2f}"
    if fu['gse'] > BCP['MSE'] * se1 or fu['sc2'] > BCP['MCHI'] * max(f1['sc2'], f2['sc2']):
        if log: log(f'BC merge no: {why}')
        return None
    mb = R9.zfill(cv2.morphologyEx(U.astype(np.uint8), cv2.MORPH_CLOSE, kern(gap // 2 + 2)) > 0, lab)
    R = check(F, lab, edge, mb)
    if R is None: return None
    si = R['si']
    okm = R['n']['a'] >= BCP['MINB'] and R['n']['b'] == 0 and R['bad'] is None
    if log: log(f"BC merge {'yes' if okm else 'no'}: {why} segs {R['n']} static-in {si:.2f} area {int(R['body'].sum())}")
    return R if okm else None
