"""t41/lab41.py: T41 offline labeller, part 1 (slow / still camera), classical cues only - NO neural network.
Pass 1 (pass1): per slow frame t, align past and future frames by the SENSOR camera rotation (infinite homography K A_t A_s^T K^-1),
refined by an LK-feature RANSAC homography; bounded colour difference (Lab, 5x5 envelope = +-2 px tolerance) to each neighbour;
  fg  = differs from the past side AND from the future side (2nd-smallest difference per side: >= 2 frames of a side must agree);
  ARR = differs from both far-past frames, equal to the future (something arrived and stays);  DEP = mirror (stays, then leaves);
  light = shadow/highlight-like change (L ratio, chroma kept) where the background texture shows through (see-through test);
  amb   = shadow-like change on a textureless background (cannot tell a shadow from a dark solid).
Pass 2 (pass2): regions (solid + amb fg), tracks by rotation-warped overlap, mover tracks (transient + moving in world direction or
looming), one target region per frame; stopped spans = hold of a mover track's region forward / backward (bidirectional) while the region
stays identical at the same place (and ARR / DEP refine the mask); cannot-tell when the only evidence is ambiguous.
States: 0 none, 1 moving, 2 stopped, 3 cannot-tell, 4 not handled (turn >= TURN_MAX deg/s)."""
import os, sys, time, json
import numpy as np, cv2

N = '/Users/samsung-pc/MicroduckLab/nav_work/nav'
P = dict(  # defaults (variant 'v1'); override with env LAB41='{"T":16,...}'
    SC=0.5, OFF=(6, 12, 24, 48), FAR=(24, 48), T=14.0, TLOW=7.0, TURN_MAX=60.0, DC=0.015, ROTMAX=30.0,
    WL=0.6, SH_R=(0.30, 0.93), HL_R=(1.07, 2.5), SH_C=10.0, NCC=0.6, VARB=20.0, AMIN=40, FG_MAX=0.35,
    TR_MIN=5, MV_DEG=2.0, LOOM=1.3, SOLID=0.3, HOLD_T=10.0, HOLD_FRAC=0.8, HOLD_MAX_S=20.0, TWO_SIDED=0.5,
    VBORD=4, THICK=4.5, HOLD_SUP=0.5, HOLD_K=6, ONESIDE=0, SUPMODE='pre', COLP=0.004, GROW=0, PRE_N=3, PRE_GAP=30, PRE_DC=0.03, PRE_SUP=0.5, HOLD_REF='start')
P.update(json.loads(os.environ.get('LAB41', '{}')))
DBG = bool(os.environ.get('DBG41'))


# ---------------------------------------------------------------- sources
class TwinSrc:
    def __init__(self, tag):
        sys.path.insert(0, f'{N}/t7'); sys.path.insert(0, f'{N}/g7'); import cam
        z = np.load(f'{N}/t19/res/rs_{tag}.npz'); self.tag = tag
        self.A = np.transpose(z['Rr_cv'], (0, 2, 1)).copy(); self.C = z['Cr'].copy(); self.t = z['sim_t'].copy(); self.n = len(self.t)
        self.Kf = np.array([[cam.F, 0, cam.CX], [0, cam.F, cam.CY], [0, 0, 1.0]]); self.gap = np.zeros(self.n, bool)
        self.dir = f'{N}/t9/runs/{tag}_frames'; self.fps = 1.0 / np.median(np.diff(self.t))

    def bgr(self, i):
        return cv2.imread(f'{self.dir}/{i:06d}.jpg')


class SimSrc:
    """vision-sim sequence (t31/sim31, + t34 long), setting S: sensor rel / stp integrated to poses; frames kept in RAM (small)."""
    def __init__(self, seq, setting='S'):
        sys.path.insert(0, f'{N}/t31'); sys.path.insert(0, f'{N}/t34'); import sim31, sim34  # noqa
        self.tag = seq.replace('/', '__') + '_' + setting; self.seq = seq
        A = [np.eye(3)]; C = [np.zeros(3)]; t = []; gap = []; self.full = []
        for k, f in enumerate(sim31.frames(seq, setting)):
            if k:
                a = f['rel'] @ A[-1]; A.append(a); C.append(C[-1] - a.T @ f['stp'])
            t.append(f['sim_t']); gap.append(bool(f['gap'])); self.full.append(cv2.imencode('.png', f['bgr'])[1])
        self.A = np.array(A); self.C = np.array(C); self.t = np.array(t); self.gap = np.array(gap); self.n = len(t)
        self.Kf = np.asarray(sim31.K(seq), float); self.fps = sim31.fps_of(seq)

    def bgr(self, i):
        return cv2.imdecode(self.full[i], cv2.IMREAD_COLOR)


def turn_rate(src):
    n = src.n; a = np.zeros(n)
    for i in range(1, n):
        a[i] = np.degrees(np.arccos(np.clip((np.trace(src.A[i] @ src.A[i - 1].T) - 1) / 2, -1, 1)))
    dt = np.r_[1.0 / src.fps, np.diff(src.t)]; r = a / np.maximum(dt, 1e-3); r[src.gap] = 0
    return np.convolve(r, np.ones(5) / 5, 'same')


def segid(src):
    """segment id: frames across a sim gap (teleport) are never compared"""
    return np.cumsum(src.gap)


# ---------------------------------------------------------------- pass 1
class Cache:
    def __init__(self, src):
        self.src = src; self.d = {}; s = P['SC']
        self.K = src.Kf.copy(); self.K[:2] *= s; self.Ki = np.linalg.inv(self.K)
        b = src.bgr(0); self.H, self.W = int(round(b.shape[0] * s)), int(round(b.shape[1] * s))
        self.k5 = np.ones((5, 5), np.uint8)

    def get(self, i):
        if i in self.d: return self.d[i]
        b = cv2.resize(self.src.bgr(i), (self.W, self.H), interpolation=cv2.INTER_AREA)
        lab = cv2.cvtColor(b, cv2.COLOR_BGR2LAB).astype(np.float32)
        g = cv2.cvtColor(b, cv2.COLOR_BGR2GRAY)
        pts = cv2.goodFeaturesToTrack(g, 200, 0.01, 6)
        e = dict(lab=lab, dil=cv2.dilate(lab, self.k5), ero=cv2.erode(lab, self.k5), g=g, pts=pts, bgr=b)
        self.d[i] = e; return e

    def drop_below(self, i):
        for k in [k for k in self.d if k < i]: del self.d[k]


def homog(c, t, s):
    """homography mapping pixels of frame s into frame t (sensor rotation, LK/RANSAC refined); returns (H, refined flag)"""
    A = c.src.A; Hs = c.K @ A[t] @ A[s].T @ c.Ki
    et, es = c.get(t), c.get(s); p = et['pts']
    if p is None or len(p) < 20: return Hs, False
    Hi = np.linalg.inv(Hs); q0 = cv2.perspectiveTransform(p, Hi)
    q, st, _ = cv2.calcOpticalFlowPyrLK(et['g'], es['g'], p, q0.copy(), winSize=(15, 15), maxLevel=2,
                                        flags=cv2.OPTFLOW_USE_INITIAL_FLOW)
    ok = st[:, 0] == 1
    if ok.sum() < 20: return Hs, False
    Hr, inl = cv2.findHomography(q[ok], p[ok], cv2.RANSAC, 1.5)
    if Hr is None or inl.sum() < max(20, 0.4 * ok.sum()): return Hs, False
    cor = np.array([[[0, 0]], [[c.W, 0]], [[0, c.H]], [[c.W, c.H]]], np.float32)
    if np.abs(cv2.perspectiveTransform(cor, Hr) - cv2.perspectiveTransform(cor, Hs)).max() > 12: return Hs, False
    return Hr, True


def bdiff(lab, dil, ero):
    w = np.array([P['WL'], 1, 1], np.float32)
    d = np.maximum(np.maximum(lab - dil, ero - lab), 0) * w
    return d.max(2)


def pass1(src, out, rate=None, f0=0, f1=None):
    """per-frame maps (packed bits) for frames with turn < TURN_MAX"""
    rate = turn_rate(src) if rate is None else rate; seg = segid(src); n = src.n; f1 = n if f1 is None else f1
    c = Cache(src); H, W = c.H, c.W; T = P['T']; ones = np.ones((H, W), np.uint8)
    fs = src.fps * 0.06; offs = [max(1, int(round(o * fs))) for o in P['OFF']]   # twin 16.7 fps = reference
    keys = ('fg', 'amb', 'light', 'arr', 'dep'); maps = {k: [] for k in keys}
    info = dict(i=[], npast=[], nfut=[], nref=[], fgfrac=[], sec=[])
    t0all = time.time()
    for t in range(f0, f1):
        if rate[t] >= P['TURN_MAX']: continue
        ts = time.time(); et = c.get(t); lab = et['lab']
        side = {}; mids = []; nref = 0; far = {}
        for sgn in (-1, 1):
            D = []
            for o, oo in zip(offs, P['OFF']):
                s = t + sgn * o
                if s < 0 or s >= n or seg[s] != seg[t] or rate[s] >= P['TURN_MAX'] * 1.5: continue
                if np.linalg.norm(src.C[s] - src.C[t]) > P['DC']: continue
                ang = np.degrees(np.arccos(np.clip((np.trace(src.A[t] @ src.A[s].T) - 1) / 2, -1, 1)))
                if ang > P['ROTMAX']: continue
                Hm, rf = homog(c, t, s); nref += rf; es = c.get(s)
                val = cv2.warpPerspective(ones, Hm, (W, H), flags=cv2.INTER_NEAREST)
                val = cv2.erode(val, np.ones((2 * P['VBORD'] + 1,) * 2, np.uint8), borderValue=0) > 0   # no warp-border pixels
                dl = cv2.warpPerspective(es['dil'], Hm, (W, H)); er = cv2.warpPerspective(es['ero'], Hm, (W, H))
                mid = cv2.warpPerspective(es['lab'], Hm, (W, H))
                # global gain (auto exposure on a real camera)
                gm = val & (np.abs(lab[..., 0] - mid[..., 0]) < 25)
                if gm.sum() > 500:
                    g = np.median(lab[..., 0][gm] + 1) / np.median(mid[..., 0][gm] + 1)
                    if 0.8 < g < 1.25: dl[..., 0] *= g; er[..., 0] *= g; mid[..., 0] *= g
                d = bdiff(lab, dl, er); d[~val] = np.inf; D.append(d); mids.append(np.where(val[..., None], mid, np.nan))
                if oo in P['FAR']: far.setdefault(sgn, []).append(d)
            if D:
                S = np.sort(np.array(D), 0); cnt = np.isfinite(S).sum(0)
                v = np.where(cnt >= 2, S[min(1, len(D) - 1)], S[0]); v[cnt == 0] = np.nan
            else:
                v = np.full((H, W), np.nan)
            side[sgn] = (v, len(D))
        dp, np_ = side[-1]; dfu, nf = side[1]
        both = np.isfinite(dp) & np.isfinite(dfu)
        if P['ONESIDE']: fg = np.where(both, (dp > T) & (dfu > T), np.where(np.isfinite(dp), dp > T, np.where(np.isfinite(dfu), dfu > T, False)))
        else: fg = both & (dp > T) & (dfu > T)   # a pixel seen on one side only cannot tell (v3)
        def farmap(sgn, other):
            if sgn not in far or len(far[sgn]) < 2: return np.zeros((H, W), bool)
            m = np.min(np.array(far[sgn]), 0)
            return (m > T) & np.isfinite(m) & (np.nan_to_num(other, nan=1e9) < P['TLOW'])
        arr = farmap(-1, dfu); dep = farmap(1, dp)
        # light / ambiguous: compare with the background = median of the aligned neighbours
        bg = np.nanmedian(np.array(mids), 0) if mids else np.full_like(lab, np.nan)
        Lt, Lb = lab[..., 0], bg[..., 0]
        r = (Lt + 1) / (np.nan_to_num(Lb, nan=0) + 1)
        chroma = np.abs(lab[..., 1] - bg[..., 1]) + np.abs(lab[..., 2] - bg[..., 2])
        shl = ((r > P['SH_R'][0]) & (r < P['SH_R'][1]) | (r > P['HL_R'][0]) & (r < P['HL_R'][1])) & (chroma < P['SH_C'])
        Lbz = np.nan_to_num(Lb, nan=0)
        mt, mb = cv2.blur(Lt, (7, 7)), cv2.blur(Lbz, (7, 7))
        vt = cv2.blur(Lt * Lt, (7, 7)) - mt * mt; vb = cv2.blur(Lbz * Lbz, (7, 7)) - mb * mb
        cov = cv2.blur(Lt * Lbz, (7, 7)) - mt * mb; ncc = cov / np.sqrt(np.maximum(vt * vb, 1e-3))
        tex = vb > P['VARB']
        light = fg & shl & tex & (ncc > P['NCC']); amb = fg & shl & ~tex
        solid = fg & ~light & ~amb
        for k, m in (('fg', solid), ('amb', amb), ('light', light), ('arr', arr & ~light), ('dep', dep & ~light)):
            maps[k].append(np.packbits(m))
        info['i'].append(t); info['npast'].append(np_); info['nfut'].append(nf); info['nref'].append(nref)
        info['fgfrac'].append(float((solid | amb).mean())); info['sec'].append(time.time() - ts)
        c.drop_below(t - max(offs) - 1)
        if len(info['i']) % 500 == 0:
            print(f'{src.tag} t={t} {len(info["i"])} frames {np.mean(info["sec"][-500:]):.3f} s/f', flush=True)
    out_d = {k: np.array(v) for k, v in maps.items()}; out_d.update({k: np.array(v) for k, v in info.items()})
    np.savez_compressed(out, H=H, W=W, rate=rate, P=json.dumps(P), **out_d)
    return time.time() - t0all


# ---------------------------------------------------------------- pass 2
def unpack(a, H, W):
    return np.unpackbits(a)[:H * W].reshape(H, W).astype(bool)


def pass2(src, p1file, out):
    z = dict(np.load(p1file)); H, W = int(z['H']), int(z['W']); rate = z['rate']; n = src.n
    idx = z['i']; pos = -np.ones(n, int); pos[idx] = np.arange(len(idx))
    c = Cache(src); K, Ki = c.K, c.Ki; A = src.A; seg = segid(src)
    k3 = np.ones((3, 3), np.uint8); k5 = np.ones((5, 5), np.uint8)
    # regions per frame
    R = {}   # t -> list of dict(mask, area, cen, solid, half)
    for t in idx:
        j = pos[t]; fg = unpack(z['fg'][j], H, W); am = unpack(z['amb'][j], H, W)
        half = (z['npast'][j] == 0) or (z['nfut'][j] == 0)
        if z['fgfrac'][j] > P['FG_MAX'] or z['npast'][j] + z['nfut'][j] == 0 or (not P['ONESIDE'] and min(z['npast'][j], z['nfut'][j]) == 0): R[t] = None; continue   # no / broken background
        m = cv2.morphologyEx((fg | am).astype(np.uint8), cv2.MORPH_OPEN, k3)
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, k5)
        nl, lab, st, cen = cv2.connectedComponentsWithStats(m, connectivity=8)
        L = []
        for k in range(1, nl):
            if st[k, 4] < P['AMIN']: continue
            mk = lab == k; a = int(st[k, 4])
            x, y, w, h = st[k, :4]; sub = np.pad(mk[y:y + h, x:x + w], 1).astype(np.uint8)
            if cv2.distanceTransform(sub, cv2.DIST_L2, 3).max() < P['THICK']: continue   # thin line = edge misalignment, not a body
            L.append(dict(mask=mk, area=a, cen=cen[k], solid=float((fg & mk).sum()) / a, half=half, bb=st[k, :4]))
        R[t] = L
    # tracks: link t-1 -> t (any earlier processed frame within 3 frames, same segment) by warped overlap
    def ray(t, u, v):
        d = A[t].T @ (Ki @ np.array([u, v, 1.0])); return d / np.linalg.norm(d)
    def warpm(mask, t_from, t_to):
        Hm = K @ A[t_to] @ A[t_from].T @ Ki
        return cv2.warpPerspective(mask.astype(np.uint8), Hm, (W, H), flags=cv2.INTER_NEAREST) > 0
    tracks = []; prev = []   # prev: list of (t, labelmap int32, regions)
    for t in idx:
        if R.get(t) is None: continue
        prev = [p for p in prev if 0 < t - p[0] <= 3 and seg[p[0]] == seg[t]]
        cur = np.zeros((H, W), np.int32)
        for k, r in enumerate(R[t]): cur[r['mask']] = k + 1
        best = {}   # region k -> (overlap, tid)
        for tp, lm, rp in prev[::-1]:
            Hm = K @ A[t] @ A[tp].T @ Ki
            w = cv2.warpPerspective(lm.astype(np.float32), Hm, (W, H), flags=cv2.INTER_NEAREST).astype(np.int32)
            pair = (w > 0) & (cur > 0)
            if not pair.any(): continue
            cnt = np.bincount(w[pair] * 1000 + cur[pair]); nz = np.nonzero(cnt)[0]
            wa = np.bincount(w.ravel(), minlength=len(rp) + 1)
            for code in nz:
                a, b = code // 1000, code % 1000; ov = cnt[code] / max(1, min(wa[a], R[t][b - 1]['area']))
                if ov >= 0.15 and ov > best.get(b, (0, None))[0]: best[b] = (ov, rp[a - 1]['tid'])
        used = set()
        for b in sorted(best, key=lambda b: -best[b][0]):
            ov, tid = best[b]
            if tid in used: continue
            used.add(tid); R[t][b - 1]['tid'] = tid; tracks[tid].append((t, R[t][b - 1]))
        for r in R[t]:
            if 'tid' not in r: r['tid'] = len(tracks); tracks.append([(t, r)])
        prev.append((t, cur, R[t]))
    # mover decision per track
    mover = np.zeros(len(tracks), bool); tscore = np.zeros(len(tracks))
    for tid, tr in enumerate(tracks):
        if len(tr) < P['TR_MIN']: continue
        rays = np.array([ray(t, *r['cen']) for t, r in tr]); areas = np.array([r['area'] for t, r in tr], float)
        ang = np.degrees(np.arccos(np.clip(rays @ rays[0], -1, 1))).max()
        loom = areas.max() / max(areas.min(), 1)
        sol = np.mean([r['solid'] for t, r in tr]); two = np.mean([not r['half'] for t, r in tr])
        ok = (ang >= P['MV_DEG'] or loom >= P['LOOM']) and sol >= P['SOLID'] and two >= P['TWO_SIDED']
        mover[tid] = ok; tscore[tid] = len(tr) * np.sqrt(np.median(areas)) * (1 if ok else 0)
    # per-frame choice (moving)
    no_nb = set()
    state = np.full(n, 4, np.int8); state[idx] = 0; masks = {}; src_tid = -np.ones(n, int)
    for t in idx:
        if R.get(t) is None: state[t] = 3; continue
        if t in no_nb: state[t] = 3
        mv = [r for r in R[t] if mover[r['tid']]]
        if mv:
            r = max(mv, key=lambda r: (tscore[r['tid']], r['area'])); state[t] = 1; masks[t] = r['mask']; src_tid[t] = r['tid']
        elif any(r['area'] >= 2 * P['AMIN'] and len(tracks[r['tid']]) >= 3 for r in R[t]):
            state[t] = 3   # transient regions that are not confirmed movers: cannot tell
    # stopped: hold forward from each mover track's end, backward from its start, while identical at the same place
    def qbin(lab):
        q = lab.astype(np.int32); return (q[..., 0] // 32) * 256 + (q[..., 1] // 16) * 16 + q[..., 2] // 16
    def colmodel(tid):
        h = np.zeros(2048)
        for t, r in tracks[tid][::max(1, len(tracks[tid]) // 30)]:
            h += np.bincount(qbin(c.get(t)['lab'])[r['mask']], minlength=2048)
        return h / max(1, h.sum())
    def fits(t, hm):
        return hm[qbin(c.get(t)['lab'])] >= P['COLP']
    def presup(tid, t1, m1, step):
        """the held region at t1 vs the same place before the track began (forward) / after it ended (backward): an object that
        arrived must differ there; background (a ghost of the passing mover) looks the same. None = no usable reference."""
        tr = tracks[tid]; tb = tr[0][0] if step > 0 else tr[-1][0]; out = []
        for s in range(tb - step, tb - step * P['PRE_GAP'], -step):
            if not (0 <= s < n) or pos[s] < 0 or seg[s] != seg[t1] or np.linalg.norm(src.C[s] - src.C[t1]) > P['PRE_DC']: continue
            Hm = K @ A[t1] @ A[s].T @ Ki; es, e1 = c.get(s), c.get(t1)
            val = cv2.warpPerspective(np.ones((H, W), np.uint8), Hm, (W, H), flags=cv2.INTER_NEAREST) > 0
            if (val & m1).sum() < 0.7 * m1.sum(): continue
            d = bdiff(e1['lab'], cv2.warpPerspective(es['dil'], Hm, (W, H)), cv2.warpPerspective(es['ero'], Hm, (W, H)))
            out.append((d[m1 & val] > P['T']).mean())
            if len(out) >= P['PRE_N']: break
        return float(np.median(out)) if out else None
    def hold(tid, t_start, mask0, step):
        hm = colmodel(tid)
        if P['GROW']:   # colour proposes the object's extent around the last moving region (one connected region)
            g = fits(t_start, hm) & cv2.dilate(mask0.astype(np.uint8), np.ones((P['GROW'],) * 2, np.uint8)).astype(bool) | mask0
            nl, lb = cv2.connectedComponents(g.astype(np.uint8)); ks = np.unique(lb[mask0]); mask0 = np.isin(lb, ks[ks > 0])
        if P['SUPMODE'] == 'pre':
            ps = presup(tid, t_start, mask0, step)
            DBG and print('hold', tid, t_start, step, 'pre', ps)
            if ps is None or ps < P['PRE_SUP']: return
        t_prev, m_prev = t_start, mask0; t = t_start + step; t_lim = P['HOLD_MAX_S'] * src.fps; done = []; sup = []
        while 0 <= t < n and abs(t - t_start) <= t_lim and state[t] in (0, 3) and seg[t] == seg[t_start] and pos[t] >= 0:
            m = warpm(m_prev, t_prev, t)
            if m.sum() < 0.5 * m_prev.sum() or m.sum() < P['AMIN']:
                DBG and print('hold', tid, t_start, step, t, 'out of view/size', m.sum()); break
            j = pos[t]
            mapk = 'arr' if step > 0 else 'dep'
            ad = unpack(z[mapk][j], H, W) | unpack(z['fg'][j], H, W)
            ad = cv2.morphologyEx(ad.astype(np.uint8), cv2.MORPH_OPEN, k3) > 0
            if len(sup) < P['HOLD_K'] and P['SUPMODE'] != 'pre':
                sa = (ad & m).sum() / max(1, m.sum()); sc = (fits(t, hm) & m).sum() / max(1, m.sum())
                sup.append({'arr': sa, 'col': sc, 'either': max(sa, sc)}[P['SUPMODE']])
                if len(sup) == P['HOLD_K'] and np.mean(sup) < P['HOLD_SUP']:
                    for f in done: state[f] = 0; masks.pop(f, None); src_tid[f] = -1   # not an object that stopped here
                    DBG and print('hold', tid, t_start, step, t, 'support', np.round(sup, 2)); return
            # refine with the arrival / departure map where it overlaps the held region
            if (ad & m).sum() > 0.5 * m.sum():
                nl, lab, st, _ = cv2.connectedComponentsWithStats(ad.astype(np.uint8))
                ks = np.unique(lab[m & ad]); ks = ks[ks > 0]; mm = np.isin(lab, ks)
                if 0.6 * m.sum() < mm.sum() < 1.6 * m.sum(): m = mm
            # identical at the same place: bounded diff of the frame vs the previous frame warped in
            tr_ = t_prev if (P['HOLD_REF'] == 'prev' or not done) else done[0]   # 'start': vs the first held frame (no slow drift)
            et, ep = c.get(t), c.get(tr_); Hm = K @ A[t] @ A[tr_].T @ Ki
            dl = cv2.warpPerspective(ep['dil'], Hm, (W, H)); er = cv2.warpPerspective(ep['ero'], Hm, (W, H))
            d = bdiff(et['lab'], dl, er)
            if (d[m] < P['HOLD_T']).mean() < P['HOLD_FRAC']:
                DBG and print('hold', tid, t_start, step, t, 'changed', round(float((d[m] < P['HOLD_T']).mean()), 2), 'sup', np.round(sup, 2)); break
            state[t] = 2; masks[t] = m; src_tid[t] = tid; done.append(t); t_prev, m_prev = t, m; t += step
        if P['SUPMODE'] != 'pre' and len(sup) < P['HOLD_K'] and (not sup or np.mean(sup) < P['HOLD_SUP']):
            for f in done: state[f] = 0; masks.pop(f, None); src_tid[f] = -1
    for tid in np.nonzero(mover)[0]:
        tr = tracks[tid]
        if tr[-1][1]['area'] >= 2 * P['AMIN']: hold(tid, tr[-1][0], tr[-1][1]['mask'], 1)
        if tr[0][1]['area'] >= 2 * P['AMIN']: hold(tid, tr[0][0], tr[0][1]['mask'], -1)
        c.d.clear()
    # pack output
    ts = np.array(sorted(masks)); mk = np.array([np.packbits(masks[t]) for t in ts]) if len(ts) else np.zeros((0, (H * W + 7) // 8), np.uint8)
    np.savez_compressed(out, state=state, mt=ts, mk=mk, tid=src_tid, H=H, W=W, rate=rate, ntracks=len(tracks), nmover=int(mover.sum()))
    return state


if __name__ == '__main__':
    kind, tag, outd = sys.argv[1], sys.argv[2], sys.argv[3]
    src = TwinSrc(tag) if kind == 'twin' else SimSrc(tag)
    stem = f'{outd}/{src.tag}'
    if not os.path.exists(f'{stem}.p1.npz') or os.environ.get('REDO1'):
        sec = pass1(src, f'{stem}.p1.npz'); print(src.tag, 'pass1', round(sec, 1), 's', flush=True)
    t0 = time.time(); st = pass2(src, f'{stem}.p1.npz', f'{stem}.lab.npz')
    print(src.tag, 'pass2', round(time.time() - t0, 1), 's states', np.bincount(st, minlength=5).tolist(), flush=True)
