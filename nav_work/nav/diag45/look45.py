"""diag45/look45.py TAG: offline replay of the T42 fixation decision (fixate42 colour-edge test) and variants on every case of
out/TAG.cases45.json (design 055 diag45). Frames t0-4 s .. t0+4 s of each case; candidate mask = disk r 12 px (full res) at the lock
point where known (online lock points / synthetic point), else carried by the frame homography (emulated sensor pose, as online),
backwards before the first known point. Per frame with emulated camera turn < 30 deg/s:
  eh  = fixate42 evidence, half res, emulated pose (== online code; s=1 checked equal to fixate42._evidence)
  et  = half res, TRUE pose;  ef = full res (s=2), emulated pose;  em = half res, emulated pose, candidate = seg truth mask (target cases)
  rv  = t43b relative test (rel43b.RelMotion.evidence_rel, REL_SET, emulated pose, buffer from t0-4 s)
Out out/TAG.look45.jsonl: one row per case with per-frame arrays (frame, we, wt, verdict codes, eh mf/cond/ne, point, inside distance)
and the variant decisions (see DEC). Prints a summary line."""
import sys, os, json, time
os.environ.setdefault('OMP_NUM_THREADS', '1')
import numpy as np, cv2
N = '/Users/samsung-pc/MicroduckLab/nav_work/nav'
for p in (f'{N}/seg44', f'{N}/t42', f'{N}/t43', f'{N}/t43b'): sys.path.insert(0, p)
import render44 as R4, rel43b as RL
tag = sys.argv[1]; OUT = f'{N}/diag45/out'; RUNS = f'{N}/t34/runs'
ONLY = os.environ.get('ONLY')   # dev: comma list of case indices
K = np.array([[434.55844123, 0, 179.5], [0, 434.55844123, 319.5], [0, 0, 1]]); Ki = np.linalg.inv(K)
Z = np.load(f'{OUT}/{tag}.pose45.npz'); T = Z['sim_t']; n = len(T)
S = dict(np.load(f'{N}/seg44/seg/{tag}.seg44.npz'))
CS = json.load(open(f'{OUT}/{tag}.cases45.json'))['cases']
MF, CMIN, EX, LO, WIN, TMAX = 0.25, 0.05, 1.0, 20.0, 4, 1.6     # FIXATE=45:20:4:1.6:0.25:3:6:turn:0.05
RPS = dict(RL.RP); RPS.update(RL.REL_SET)
VC = {'move': 1, 'still': 2, None: 0}


def fidx(t): return int(np.clip(np.searchsorted(T, t - 1e-3), 0, n - 1))


def Hm(R, C, i, j):
    """homography mapping frame j pixels -> frame i (floor plane + rotation), as trk_live34"""
    rel = R[i].T @ R[j]; stp = R[i].T @ (C[j] - C[i]); nr = R[i].T @ np.array([0, 0, -1.0])
    return K @ (rel + np.outer(stp, nr) / max(C[i][2], 1e-6)) @ Ki


def evid(c, pc, H, m, s):
    """fixate42.Fixate._evidence generalised to scale s (1 = half res 180x320 as online, 2 = full res). c, pc float32 RGB at that
    scale; H full-res homography prev -> now; m bool mask at that scale. Thresholds in px scale with s."""
    Wd, Hd = 180 * s, 320 * s
    Sm = np.diag([s / 2, s / 2, 1.0]); Hh = Sm @ np.asarray(H, float) @ np.linalg.inv(Sm)
    wp = cv2.warpPerspective(pc, Hh, (Wd, Hd), flags=cv2.INTER_LINEAR, borderValue=(-1.0, -1.0, -1.0))
    val = wp[..., 0] >= 0
    gx = cv2.Sobel(c, cv2.CV_32F, 1, 0, ksize=3) / 8.0; gy = cv2.Sobel(c, cv2.CV_32F, 0, 1, ksize=3) / 8.0
    m2 = gx * gx + gy * gy; ch = m2.argmax(-1)[..., None]
    gxc = np.take_along_axis(gx, ch, -1)[..., 0]; gyc = np.take_along_axis(gy, ch, -1)[..., 0]
    mag = np.sqrt(gxc * gxc + gyc * gyc)
    dI = np.take_along_axis(c - wp, ch, -1)[..., 0]
    ys, xs = np.nonzero(m)
    if len(xs) == 0: return None
    x0, x1, y0, y1 = xs.min(), xs.max(), ys.min(), ys.max(); mw, mh = x1 - x0 + 1, y1 - y0 + 1
    ex_, ey_ = max(10 * s, mw // 2), max(10 * s, mh // 2)
    X0, X1, Y0, Y1 = max(0, x0 - ex_), min(Wd, x1 + ex_ + 1), max(0, y0 - ey_), min(Hd, y1 + ey_ + 1)
    roi = np.zeros(m.shape, bool); roi[Y0:Y1, X0:X1] = True
    thr = max(4.0, 0.3 * float(np.percentile(mag[roi], 90)))
    edge = (mag > thr) & val
    _, lab = cv2.connectedComponents((~edge & roi).astype(np.uint8), connectivity=4)
    touch = np.unique(lab[m & ~edge & roi]); touch = touch[touch > 0]
    reg = np.isin(lab, touch) | m
    k7 = 6 * s + 1; k21 = 20 * s + 1
    cand = edge & roi & (cv2.dilate(reg.astype(np.uint8), np.ones((k7, k7), np.uint8)) > 0)
    sn = np.clip(-dI / np.maximum(mag, 1e-3), -4.0 * s, 4.0 * s)
    bge = edge & (cv2.dilate(roi.astype(np.uint8), np.ones((k21, k21), np.uint8)) == 0)
    nb = int(bge.sum()); sig = float(np.median(np.abs(sn[bge]))) if nb >= 30 * s else 0.15 * s
    tm = max(0.35 * s, 2.5 * sig)
    ne = 0; wm = 0.0; wt = 0.0; Tn = np.zeros((2, 2)); A = []; bv = []; ww = []
    cx, cy = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
    yy, xx = np.nonzero(cand)
    if len(xx) == 0: return None
    ts = 8 * s; key = (yy // ts) * 64 + (xx // ts)
    o = np.argsort(key, kind='stable'); yy, xx, key = yy[o], xx[o], key[o]
    cuts = np.flatnonzero(np.diff(key)) + 1
    for ys_, xs_ in zip(np.split(yy, cuts), np.split(xx, cuts)):
        nn = len(xs_)
        if nn < 4 * s: continue
        g = mag[ys_, xs_]; s_ = sn[ys_, xs_]; w = float(g.sum()); ne += nn; wt += w
        if float(np.median(np.abs(s_))) > tm: wm += w
        nx, ny = gxc[ys_, xs_] / np.maximum(g, 1e-3), gyc[ys_, xs_] / np.maximum(g, 1e-3)
        Tn += np.array([[(g * nx * nx).sum(), (g * nx * ny).sum()], [(g * nx * ny).sum(), (g * ny * ny).sum()]])
        A.append(np.stack([nx, ny, nx * (xs_ - cx) + ny * (ys_ - cy)], -1)); bv.append(s_); ww.append(g)
    if ne < 15 * s or wt <= 0: return None
    cond = float(np.linalg.eigvalsh(Tn)[0] / max(np.trace(Tn), 1e-6))
    A = np.concatenate(A); bv = np.concatenate(bv); ww = np.concatenate(ww)
    try: exr = float(np.linalg.lstsq(A * ww[:, None], bv * ww, rcond=None)[0][2])
    except Exception: exr = 0.0
    return dict(mf=round(float(wm / wt), 3), cond=round(cond, 3), ne=ne, ex=round(exr, 4), tm=round(tm, 3), nb=nb, sig=round(sig, 3))


def fverdict(e):
    if e is None: return None
    if e['mf'] >= MF or abs(e['ex']) >= EX: return 'move'
    if e['mf'] < 0.5 * MF and e['cond'] >= CMIN: return 'still'
    return None


def decide(v):
    n_ = len(v); nm, ns = v.count('move'), v.count('still')
    if n_ == 0: return 'none'
    if nm * 2 >= n_ and nm > 0: return 'ok'
    if ns * 2 > n_: return 'rej'
    return 'unk'


def online_rule(fr, vs, we, i0, t0):
    """fixate42 order: still frames from the birth frame (first one has no previous picture -> None), stop at WIN, or at TMAX
    (>= 2 still frames -> decide, else timeout)"""
    v = []
    for k, x in zip(fr, vs):
        if k < i0 or we[k] >= LO: continue
        if T[k] - t0 > TMAX + 1e-6: break
        v.append(None if k == i0 else x)
        if len(v) >= WIN: break
    if len(v) < WIN and len(v) < 2: return 'timeout', v
    return decide(v), v


HS = float(os.environ.get('HS', '1'))   # online 'half' -> full-res disk radius factor


def disk(u, v, s, r=12.0):
    m = np.zeros((320 * s, 180 * s), np.uint8)
    cv2.circle(m, (int(round(u * s / 2)), int(round(v * s / 2))), max(1, int(round(r * s / 2))), 1, -1)
    return m > 0


def rgb_at(i, cache):
    if i not in cache:
        b = cv2.imread(f'{RUNS}/{tag}_frames/{i:06d}.jpg'); cache[i] = cv2.cvtColor(b, cv2.COLOR_BGR2RGB)
        if len(cache) > 300: cache.pop(next(iter(cache)))
    return cache[i]


def run_case(c, cache):
    t0 = c['t0']; i0 = c['i0']; lo, hi = fidx(t0 - 4.0), fidx(t0 + 4.0)
    pts = {int(k): v for k, v in c['pts'].items()}
    fr = list(range(lo, hi + 1))
    # candidate point per frame (full-res); carried masks handled at full res via a point+homography (disk stays a disk)
    known = sorted(k for k in pts if lo <= k <= hi)
    P = {}
    if known:
        for k in known: P[k] = np.array(pts[k][:2], float)
        rads = {k: (pts[k][2] if c.get('rfull') else max(6.0, HS * pts[k][2])) for k in known}
        k0 = known[0]
        for k in range(k0 - 1, lo - 1, -1):   # backwards: carry the point with frame k+1 -> k
            q = Hm(Z['Re'], Z['Ce'], k, k + 1) @ np.r_[P[k + 1], 1.0]; P[k] = q[:2] / q[2]
        for k in range(k0 + 1, hi + 1):
            if k in P: continue
            q = Hm(Z['Re'], Z['Ce'], k, k - 1) @ np.r_[P[k - 1], 1.0]; P[k] = q[:2] / q[2]
    else:
        return None
    E = RL.RelMotion(K); rows = []; prev = None; tgt = c['lab'] != 'F' and c['lab'] != 'S'
    ms = dict(eh=[], ef=[], rv=[])
    for k in fr:
        rgb = rgb_at(k, cache)
        gap = prev is None
        rel = None if gap else Z['Re'][k].T @ Z['Re'][k - 1]; stp = None if gap else Z['Re'][k].T @ (Z['Ce'][k - 1] - Z['Ce'][k])
        E.push(rgb, T[k], gap, rel, stp)
        we, wt = float(Z['we'][k]), float(Z['wt'][k])
        u, v = P[k]; rr = rads[min(rads, key=lambda q: abs(q - k))]; inimg = -8 <= u < 368 and -8 <= v < 648
        row = dict(r=round(rr, 1), k=k, we=round(we, 1), wt=round(wt, 1), u=round(float(u), 1), v=round(float(v), 1), npx=int(Z['npx'][k]))
        if prev is not None and we < 30 and inimg:
            ch = cv2.resize(rgb, (180, 320), interpolation=cv2.INTER_AREA).astype(np.float32)
            ph = cv2.resize(prev, (180, 320), interpolation=cv2.INTER_AREA).astype(np.float32)
            He, Ht = Hm(Z['Re'], Z['Ce'], k, k - 1), Hm(Z['Rt'], Z['Ct'], k, k - 1)
            mh = disk(u, v, 1, rr)
            a = time.perf_counter(); eh = evid(ch, ph, He, mh, 1); ms['eh'].append(time.perf_counter() - a)
            et = evid(ch, ph, Ht, mh, 1)
            a = time.perf_counter(); ef = evid(rgb.astype(np.float32), prev.astype(np.float32), He, disk(u, v, 2, rr), 2); ms['ef'].append(time.perf_counter() - a)
            row.update(eh=VC[fverdict(eh)], et=VC[fverdict(et)], ef=VC[fverdict(ef)])
            if eh is not None: row.update(mf=eh['mf'], cond=eh['cond'], ne=eh['ne'], sig=eh['sig'])
            if ef is not None: row.update(fmf=ef['mf'], fne=ef['ne'])
            if tgt and Z['npx'][k] >= 40:
                mk = R4.mask_of(S, k); mkh = cv2.resize(mk.astype(np.uint8), (180, 320), interpolation=cv2.INTER_NEAREST) > 0
                row['em'] = VC[fverdict(evid(ch, ph, He, mkh, 1))]
                ui, vi = int(np.clip(round(u), 0, 359)), int(np.clip(round(v), 0, 639))
                din = cv2.distanceTransform(mk.astype(np.uint8), cv2.DIST_L2, 3)[vi, ui] if mk[vi, ui] else -cv2.distanceTransform((~mk).astype(np.uint8), cv2.DIST_L2, 3)[vi, ui]
                row['din'] = round(float(din), 1)
            # relative test on the same disk mask
            Rk, Ck = Z['Re'][k], Z['Ce'][k]; nr = Rk.T @ np.array([0, 0, -1.0])
            vb = min(v + 12, 639); fd = E.foot_depth(u, vb, nr, Ck[2]) if vb < 638 else None
            zmin = max(0.25, 0.7 * fd) if fd is not None else 0.5
            a = time.perf_counter(); evr = E.evidence_rel(mh, zmin, RPS); ms['rv'].append(time.perf_counter() - a)
            vr, why = RL.verdict_rel(evr, fd, RPS); row['rv'] = VC[vr]; row['rw'] = why
        E.commit(); prev = rgb; rows.append(row)
    we_a = Z['we']
    IV = {1: 'move', 2: 'still', 0: None}
    def series(key, a, b, wmax=LO):
        return [IV[r[key]] for r in rows if key in r and a <= T[r['k']] - t0 <= b and r['we'] < wmax]
    def onl(key):
        fr_ = [r['k'] for r in rows if key in r]; vs = [IV[r[key]] for r in rows if key in r]
        return online_rule(fr_, vs, we_a, i0, t0)[0]
    comb = lambda r: (r.get('rv') or r.get('ef') or 0) if 'eh' in r else None
    for r in rows:
        if 'eh' in r: r['cb'] = comb(r)
    dec = dict(E4=onl('eh'), T4=onl('et'), F4=onl('ef'), R4=onl('rv'), TM4=onl('em') if tgt else None,
               EL=decide(series('eh', 0, 4)), EB=decide(series('eh', -4, 4)), TL=decide(series('et', 0, 4)), FL=decide(series('ef', 0, 4)),
               RL=decide(series('rv', 0, 4)), RB=decide(series('rv', -4, 4)), CL=decide(series('cb', 0, 4)), CB=decide(series('cb', -4, 4)),
               TML=decide(series('em', 0, 4)) if tgt else None,
               E2=decide(series('eh', 0, 2)), R2=decide(series('rv', 0, 2)), C2=decide(series('cb', 0, 2)))
    out = {k: c[k] for k in c if k not in ('pts', 'ev')}
    out.update(dec=dec, rows=rows, ms={k: round(1000 * float(np.median(v)), 1) if v else None for k, v in ms.items()})
    if c['kind'] == 'fix':
        out['onl_ev'] = [None if e is None else [e['mf'], e['cond'], e['ne'], e.get('sig')] for e in (c.get('ev') or [])]
    return out


t_s = time.time(); cache = {}; res = []
idx = range(len(CS)) if not ONLY else [int(x) for x in ONLY.split(',')]
with open(f'{OUT}/{tag}.look45.jsonl' + ('.dev' if ONLY else ''), 'w') as f:
    for ci in idx:
        r = run_case(CS[ci], cache)
        if r is None: continue
        r['ci'] = ci; f.write(json.dumps(r) + '\n'); res.append(r)
agree = [(r['dec']['E4'], r['res']) for r in res if r['kind'] == 'fix']
print(tag, 'cases', len(res), 'fix E4==online', sum(a == b for a, b in agree), '/', len(agree), f'{time.time() - t_s:.0f}s', flush=True)
