"""strip.py SEED...: step G by a predicted 360 deg colour strip (user 2026-11-28, design 054 17.18).
Colour map: frames taken >= GAP s before the query (every FSTEP-th) colour the own SLAM map: per image column (every 6 px)
the bearing ray meets the first obstacle at range r; rows below the horizon whose ground point is nearer than r - 5 cm
colour that FLOOR cell, rows from the obstacle's foot row up to 10 rows above the horizon colour the OBSTACLE cell
(running Lab mean per 5 cm cell).
Strip: 1 deg columns x NR rows (image rows HOR-10 .. 639). Query strip from the spin's frames (each column from the frame
whose centre is nearest in bearing). Predicted strip at a candidate (x, y, heading): per column, range to the first
obstacle; rows above the foot row = that obstacle cell's colour, below = the floor cell at the row's ground distance.
Comparison (user: edges / stripes weigh most; flat areas compared by colour but one unit per area, not per pixel):
 - regions: predicted strip flood-filled into areas of near-constant colour (dE < 8); each area ONE unit: score
   exp(-dE(query mean over the area, predicted)^2 / 2 / 12^2), weight = static prior;
 - edges: each boundary between two predicted areas ONE unit with weight 2 x the smaller prior: share of its pixels where
   the query has a colour step of the same sign within +-1 px >= half the predicted step.
 Static prior: floor 0.8; obstacle component (8-connected, own map) long side >= 1.5 m and >= 60 cells (walls) 1.0,
 >= 20 cells 0.6, smaller (chairs, balls, boxes) 0.25. Unknown / uncoloured pixels: no unit.
Score = sum(w s) / sum(w). Coarse search (0.2 m, 2 deg, +-WIN m, +-HWIN deg round the drifted estimate), refine best 6
(0.05 m, 0.5 deg). Second = best coarse > 0.5 m or > 20 deg away. Writes strip_sSEED.npz rows
(q, score, second, pos_err, head_err, drift_pos, drift_head, coloured_cells) and DRAW=1 strip images."""
import sys, os, json, math, numpy as np, cv2
argv = sys.argv[1:]; sys.argv = ['lm.py']
os.environ.setdefault('GDATA', '2')
exec(open('/Users/samsung-pc/MicroduckLab/nav_work/nav/g4/lm.py').read().split('rows = []')[0])
src = open('/Users/samsung-pc/MicroduckLab/nav_work/nav/g7/lmap.py').read()
exec(src[src.index('def load_grid'):src.index('def visible')])
CAMH = 0.25; NR = 24; ROW0 = HOR - 10; ROWS = np.linspace(ROW0, 639, NR)
WIN = float(os.environ.get('WIN', '1.2')); HWIN = float(os.environ.get('HWIN', '50')); GAP = float(os.environ.get('GAP', '30'))
FSTEP = int(os.environ.get('FSTEP', '3')); DRIFT = os.environ.get('DRIFT', '1') == '1'; DRAW = os.environ.get('DRAW', '0') == '1'
rng = np.random.default_rng(int(os.environ.get('RSEED', '1')))
RMAX = 5.0
RS = np.arange(0.05, RMAX, 0.025)


def lab(im):
    L = cv2.cvtColor(im, cv2.COLOR_BGR2LAB).astype(np.float32); L[..., 0] *= 100 / 255; L[..., 1:] -= 128
    return L


def first_hit(g, h, p, ang):
    """range to the first obstacle along each angle (inf if unknown / off map first or none)"""
    X = p[0] + np.cos(ang)[:, None] * RS; Y = p[1] + np.sin(ang)[:, None] * RS
    v = blocked(g, h, X, Y)
    stop = (v == 1) | (v == 3)
    k = np.argmax(stop, 1); any_ = stop.any(1)
    r = np.where(any_ & (v[np.arange(len(ang)), k] == 1), RS[k], np.inf)
    i = np.floor((X[np.arange(len(ang)), k] - h['x0']) / h['res']).astype(int); j = np.floor((Y[np.arange(len(ang)), k] - h['y0']) / h['res']).astype(int)
    return r, i, j


def prior_map(g):
    ob = (g == 1).astype(np.uint8)
    n, lbl, st, _ = cv2.connectedComponentsWithStats(ob, connectivity=8)
    W = np.full(g.shape, 0.8, np.float32)
    for c in range(1, n):
        area = st[c, cv2.CC_STAT_AREA]; long_ = max(st[c, cv2.CC_STAT_WIDTH], st[c, cv2.CC_STAT_HEIGHT]) * 0.05
        W[lbl == c] = 1.0 if (long_ >= 1.5 and area >= 60) else (0.6 if area >= 20 else 0.25)
    return W


class ColourMap:
    def __init__(self, g, h):
        self.g, self.h = g, h
        self.sum = np.zeros(g.shape + (3,), np.float64); self.n = np.zeros(g.shape, np.float64)

    def add(self, im_lab, p, head):
        cols = np.arange(3, 360, 6)
        ang = head - np.arctan((cols - 179.5) / F)
        r, oi, oj = first_hit(self.g, self.h, p, ang)
        for k, c in enumerate(cols):
            rows = np.arange(ROW0, 640, 4)
            gd = np.where(rows > HOR, CAMH * F / np.maximum(rows - HOR, 1e-6), np.inf)
            fl = gd < r[k] - 0.05
            if fl.any():
                x = p[0] + np.cos(ang[k]) * gd[fl]; y = p[1] + np.sin(ang[k]) * gd[fl]
                i = np.floor((x - self.h['x0']) / self.h['res']).astype(int); j = np.floor((y - self.h['y0']) / self.h['res']).astype(int)
                ok = (i >= 0) & (j >= 0) & (i < self.h['w']) & (j < self.h['h'])
                np.add.at(self.sum, (j[ok], i[ok]), im_lab[rows[fl][ok], c]); np.add.at(self.n, (j[ok], i[ok]), 1)
            if np.isfinite(r[k]):
                foot = HOR + CAMH * F / r[k]
                ob = (rows <= foot) & (rows >= HOR - 10)
                if ob.any() and 0 <= oj[k] < self.h['h'] and 0 <= oi[k] < self.h['w']:
                    self.sum[oj[k], oi[k]] += im_lab[rows[ob], c].sum(0); self.n[oj[k], oi[k]] += ob.sum()

    def mean(self):
        return self.sum / np.maximum(self.n, 1)[..., None]


def query_strip(frs):
    """frs: list of (lab image, odom heading). Strip in odometry bearings: column k = bearing k deg (CCW)."""
    S = np.full((NR, 360, 3), np.nan, np.float32)
    heads = np.array([hd for _, hd in frs])
    for k in range(360):
        b = math.radians(k)
        d = (b - heads + math.pi) % (2 * math.pi) - math.pi
        m = int(np.argmin(np.abs(d)))
        if abs(d[m]) > math.radians(20):
            continue
        c = 179.5 - F * math.tan(d[m])
        if 0 <= c <= 359:
            S[:, k] = frs[m][0][ROWS.astype(int), int(round(c))]
    return S


def predict(g, h, CM, CN, PR, p):
    """predicted strip at position p in MAP bearings (column k = k deg), colour (NR,360,3) nan = unknown, prior (NR,360)"""
    ang = np.radians(np.arange(360))
    r, oi, oj = first_hit(g, h, p, ang)
    P = np.full((NR, 360, 3), np.nan, np.float32); W = np.zeros((NR, 360), np.float32)
    gd = np.where(ROWS > HOR, CAMH * F / np.maximum(ROWS - HOR, 1e-6), np.inf)
    for k in range(360):
        fl = gd < r[k]
        if fl.any():
            x = p[0] + math.cos(ang[k]) * gd[fl]; y = p[1] + math.sin(ang[k]) * gd[fl]
            i = np.floor((x - h['x0']) / h['res']).astype(int); j = np.floor((y - h['y0']) / h['res']).astype(int)
            ok = (i >= 0) & (j >= 0) & (i < h['w']) & (j < h['h'])
            rr = np.where(fl)[0][ok]; ok2 = CN[j[ok], i[ok]] >= 1
            P[rr[ok2], k] = CM[j[ok][ok2], i[ok][ok2]]; W[rr[ok2], k] = 0.8
        if np.isfinite(r[k]) and CN[oj[k], oi[k]] >= 2:
            ob = ~fl
            P[ob, k] = CM[oj[k], oi[k]]; W[ob, k] = PR[oj[k], oi[k]]
    return P, W


def units(P, W):
    """regions of near-constant predicted colour (one unit each) and boundaries between them (one unit each)"""
    known = ~np.isnan(P[..., 0])
    lbl = -np.ones(P.shape[:2], int); n = 0
    for y in range(NR):
        for x in range(360):
            if not known[y, x] or lbl[y, x] >= 0:
                continue
            st = [(y, x)]; lbl[y, x] = n
            while st:
                a, b = st.pop()
                for da, db in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                    c, d = a + da, (b + db) % 360
                    if 0 <= c < NR and known[c, d] and lbl[c, d] < 0 and np.linalg.norm(P[c, d] - P[a, b]) < 8:
                        lbl[c, d] = n; st.append((c, d))
            n += 1
    sizes = np.bincount(lbl[lbl >= 0], minlength=n)
    rw = np.array([W[lbl == k].mean() for k in range(n)]) if n else np.zeros(0)
    # boundaries: horizontal (column to column) and vertical (row to row) steps between different regions
    E = []
    for axis in (1, 0):
        A = lbl; B = np.roll(lbl, -1, axis=1) if axis == 1 else np.vstack([lbl[1:], -np.ones((1, 360), int)])
        m = (A >= 0) & (B >= 0) & (A != B)
        ys, xs = np.where(m)
        for y, x in zip(ys, xs):
            y2, x2 = (y, (x + 1) % 360) if axis == 1 else (y + 1, x)
            E.append((min(A[y, x], B[y, x]), max(A[y, x], B[y, x]), axis, y, x, y2, x2))
    return lbl, sizes, rw, E


def score(Q, P, W, U):
    """Q: query strip already in map bearings (shifted). Returns weighted unit score."""
    lbl, sizes, rw, E = U
    n = len(sizes)
    if n == 0:
        return 0.0
    ok = (lbl >= 0) & ~np.isnan(Q[..., 0])
    l = lbl[ok]; q = Q[ok]
    cnt = np.bincount(l, minlength=n)
    qm = np.stack([np.bincount(l, q[:, c], minlength=n) for c in range(3)], 1) / np.maximum(cnt, 1)[:, None]
    pm = np.stack([np.bincount(lbl[lbl >= 0], P[lbl >= 0][:, c], minlength=n) for c in range(3)], 1) / np.maximum(sizes, 1)[:, None]
    use = (sizes >= 3) & (cnt >= 0.5 * sizes)
    dE = np.linalg.norm(qm - pm, axis=1)
    s_r = np.exp(-dE ** 2 / (2 * 12 ** 2))
    num = (rw * s_r)[use].sum(); den = rw[use].sum()
    if E:
        Ea = np.array(E)
        a, b, ax, y, x, y2, x2 = Ea.T
        pst = P[y2, x2] - P[y, x]; pn = np.linalg.norm(pst, axis=1)
        good = np.zeros(len(Ea), bool)
        for dx in (-1, 0, 1):
            xs, xs2 = (x + dx) % 360, (x2 + dx) % 360
            qst = Q[y2, xs2] - Q[y, xs]
            proj = np.nansum(qst * pst, 1) / np.maximum(pn, 1e-6)
            good |= proj >= 0.5 * pn
        valid = ~np.isnan(Q[y, x, 0]) & ~np.isnan(Q[y2, x2, 0]) & (pn >= 10)
        key = a * 100000 + b
        uk, inv = np.unique(key[valid], return_inverse=True)
        if len(uk):
            share = np.bincount(inv, good[valid]) / np.bincount(inv)
            ew = 2 * np.minimum(rw[(uk // 100000).astype(int)], rw[(uk % 100000).astype(int)])
            num += (ew * share).sum(); den += ew.sum()
    return num / max(den, 1e-6)


def shift(Qo, off_deg):
    """query strip (odometry bearings) to map bearings for odom->map heading offset off_deg (1 deg columns, rounding)."""
    return np.roll(Qo, int(round(off_deg)), axis=1)


def search(g, h, CM, CN, PR, Qo, est, est_off_deg, steps):
    res = []
    for p in steps:
        P, W = predict(g, h, CM, CN, PR, p)
        U = units(P, W)
        for o in np.arange(est_off_deg - HWIN, est_off_deg + HWIN + 1e-9, 2.0):
            res.append((score(shift(Qo, o), P, W, U), p[0], p[1], o))
    return res


def free_ok(g, h, p):
    ring = p + 0.1 * np.stack([np.cos(np.arange(8) * math.pi / 4), np.sin(np.arange(8) * math.pi / 4)], 1)
    return blocked(g, h, np.array([p[0]]), np.array([p[1]]))[0] == 0 and not (blocked(g, h, ring[:, 0], ring[:, 1]) == 1).any()


for seed in map(int, argv):
    g, h, Rm, t, th = load_grid(seed)
    PR = prior_map(g)
    fr = frames(seed); sp = spins(fr)
    walls = np.array([float(l.split()[1]) for l in open(f'{CAMD(seed)}/index.txt')])[:len(fr)]
    pm_all = np.array([Rm.T @ (np.array(f[1][:2]) - t) for f in fr]); hm_all = np.array([f[1][2] - th for f in fr])
    rows = []
    qsel = [int(x) for x in os.environ.get('QS', '').split(',') if x] or range(len(sp))
    for qi in qsel:
        a, b = sp[qi]
        CMo = ColourMap(g, h)
        for k in range(0, len(fr), FSTEP):
            if walls[k] <= walls[a] - GAP:
                CMo.add(lab(cv2.imread(fr[k][0])), pm_all[k], hm_all[k])
        CM, CN = CMo.mean(), CMo.n
        frs = [(lab(cv2.imread(fr[k][0])), fr[k][2][2]) for k in range(a, b + 1)]
        Qo = query_strip(frs)
        off_true = math.degrees(float(np.angle(np.mean([np.exp(1j * (fr[k][1][2] - th - fr[k][2][2])) for k in range(a, b + 1)]))))
        p_true = pm_all[a:b + 1].mean(0)
        if DRIFT:
            dh = rng.uniform(20, 45) * rng.choice([-1, 1]); a_ = rng.uniform(0, 2 * math.pi); dr = rng.uniform(0.3, 1.0)
        else:
            dh, a_, dr = 0.0, 0.0, 0.0
        est = p_true + dr * np.array([math.cos(a_), math.sin(a_)]); est_off = off_true + dh
        coarse = [est + (dx, dy) for dx in np.arange(-WIN, WIN + 1e-9, 0.2) for dy in np.arange(-WIN, WIN + 1e-9, 0.2) if dx * dx + dy * dy <= WIN * WIN]
        coarse = [p for p in coarse if free_ok(g, h, p)]
        R1 = search(g, h, CM, CN, PR, Qo, est, est_off, coarse)
        R1.sort(key=lambda x: -x[0])
        top = R1[0]
        sec = max([x[0] for x in R1 if math.hypot(x[1] - top[1], x[2] - top[2]) > 0.5 or abs((x[3] - top[3] + 180) % 360 - 180) > 20], default=0)
        # refine the best 6 coarse candidates
        R2 = []
        for s0, x0, y0, o0 in R1[:6]:
            for dx in (-0.1, -0.05, 0, 0.05, 0.1):
                for dy in (-0.1, -0.05, 0, 0.05, 0.1):
                    p = np.array([x0 + dx, y0 + dy])
                    if not free_ok(g, h, p):
                        continue
                    P, W = predict(g, h, CM, CN, PR, p); U = units(P, W)
                    for o in np.arange(o0 - 2, o0 + 2.01, 1.0):
                        R2.append((score(shift(Qo, o), P, W, U), p[0], p[1], o))
        best = max(R2 + [top], key=lambda x: x[0])
        pe = math.hypot(best[1] - p_true[0], best[2] - p_true[1]); he = (best[3] - off_true + 180) % 360 - 180
        # score at the truth (diagnostic)
        P, W = predict(g, h, CM, CN, PR, p_true); U = units(P, W); s_true = score(shift(Qo, off_true), P, W, U)
        rows.append((qi, best[0], sec, pe, he, dr, dh, int((CN >= 1).sum()), s_true))
        print(f's{seed} q{qi}: best {best[0]:.3f} second {sec:.3f} at truth {s_true:.3f}; pos err {pe:.2f} heading err {he:.1f} (drift {dr:.2f} m {dh:.0f} deg); coloured cells {int((CN >= 1).sum())}', flush=True)
        if DRAW:
            def vis(S):
                S2 = np.nan_to_num(S.copy(), nan=0); S2[..., 0] *= 255 / 100; S2[..., 1:] += 128
                im = cv2.cvtColor(np.clip(S2, 0, 255).astype(np.uint8), cv2.COLOR_LAB2BGR)
                im[np.isnan(S[..., 0])] = (60, 0, 60)
                return cv2.resize(im[:, ::-1], (1080, NR * 6), interpolation=cv2.INTER_NEAREST)
            Pb, _ = predict(g, h, CM, CN, PR, np.array(best[1:3])); Pt, _ = predict(g, h, CM, CN, PR, p_true)
            out = np.vstack([vis(shift(Qo, off_true)), vis(Pt), vis(shift(Qo, best[3])), vis(Pb)])
            for k, txt in enumerate(('query (true heading)', 'predicted at truth', 'query (found heading)', f'predicted at found (pos err {pe:.2f} m, heading err {he:.1f} deg)')):
                cv2.putText(out, txt, (5, k * NR * 6 + 14), 0, 0.45, (255, 255, 255), 1)
            cv2.imwrite(f'strip_s{seed}_q{qi}.png', out)
    np.savez(f'strip_s{seed}{os.environ.get("TAG", "")}.npz', P=np.array(rows, float))
