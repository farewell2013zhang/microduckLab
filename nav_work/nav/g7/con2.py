"""con2.py SEED [N...]: step G concepts, stage 1b - colour regions, then motion on their edges (user principle: colour
proposes edges, motion keeps true boundaries; 2026-11-28 concepts plan, walking parallax).
Frame i and an earlier frame j (>= MINB m camera travel, <= 1.5 s); poses: odometry + logged head pose ('now'),
interpolated, image latency LAT, camera offset (cam.py). Steps:
 1. edges (Canny) of i and j; frame j's rotation refined (+-2 deg yaw / pitch) so that i's edges below the horizon,
    projected through the floor plane, land on j's edges (chamfer, clipped 6 px);
 2. each edge pixel of i below the horizon: floor-consistent if j has an edge within EPS px of its floor projection;
 3. colour regions of i: watershed seeded by flat areas (Lab gradient < GT, >= 40 px);
 4. a region is STANDING if it reaches above the horizon, or if >= SF of the edge pixels on its boundary (min 15) are
    floor-inconsistent; else floor.
 5. per column, foot = lowest standing pixel below the horizon -> its floor range. Check vs the true map (truth pose).
Writes con2_sSEED.npz rows (frame, column, range, true range) and, for frames N, drawings."""
import sys, os, json, math, numpy as np, cv2
sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/g7')
import cam
from cam import cam_pose, pix_dir, project, F, CX, CY
seed = int(sys.argv[1]); draw = [int(x) for x in sys.argv[2:]]
MINB = float(os.environ.get('MINB', '0.10')); EPS = float(os.environ.get('EPS', '2.5')); GT = float(os.environ.get('GT', '6'))
RS = float(os.environ.get('RS', '6')); SF = float(os.environ.get('SF', '0.4')); MAXTURN = float(os.environ.get('MAXTURN', '15')); MINLEN = int(os.environ.get('MINLEN', '20')); LAT = float(os.environ.get('LAT', '0.05'))
GD = os.environ.get('GDATA', '3')
CAM = f'/Users/samsung-pc/MicroduckLab/vision-sim/data/stepG_cam{GD}/s{seed}'
T = np.load('/Users/samsung-pc/MicroduckLab/vision-sim/debug/design_053/truth_map.npz')
occ, tres, tx0, ty0 = T['occ'].astype(bool), float(T['res']), float(T['x0']), float(T['y0'])
R = [json.loads(l) for l in open(f'/Users/samsung-pc/MicroduckLab/nav_work/nav/g/gx{GD}_s{seed}.jsonl') if l.startswith('{"d_odom')]
R = [r for r in R if 'head' in r]; wall = np.array([r['wall'] for r in R])
fr = []
IDX = [l.split() for l in open(f'{CAM}/index.txt')]
TBASE = os.environ.get('TBASE', 'sim' if os.path.exists(f'{CAM}/recv.txt') else 'wall')
if TBASE == 'sim':   # pair by simulation time: frames by their render sim time, log rows by sim_t (wall of both jitters)
    R = [r for r in R if r.get('sim_t') is not None]; wall = np.array([r['sim_t'] for r in R])
if os.path.exists(f'{CAM}/recv.txt'):
    # GDATA 4+: render-time stamps (twin CAM_STAMP_LOG + log_cam2 recv.txt); the receive time lags 36-94 ms (2026-11-28)
    ST = {}
    for l in open(f'/Users/samsung-pc/MicroduckLab/nav_work/nav/g/stamps_gx{GD}_s{seed}.txt'):
        p_, c_, r_, st_, w_ = l.split(); ST[(int(p_), int(c_))] = float(st_ if TBASE == 'sim' else w_)
    RW = {}
    for l in open(f'{CAM}/recv.txt'):
        n_, c_, p_ = l.split()
        if (int(p_), int(c_)) in ST:
            RW[n_] = ST[(int(p_), int(c_))]
    IDX = [(n_, str(RW[n_])) for n_, w_ in IDX if n_ in RW]
    if 'LAT' not in os.environ:
        LAT = 0.0
for n, w in IDX:
    if wall[0] + 0.2 < float(w) < wall[-1] - 0.2:
        fr.append((int(n), float(w)))


def pose(w, key=None):
    key = key or os.environ.get('POSE', 'odom')
    k = int(np.clip(np.searchsorted(wall, w), 1, len(wall) - 1)); a, b = R[k - 1], R[k]
    f = float(np.clip((w - wall[k - 1]) / max(wall[k] - wall[k - 1], 1e-6), 0, 1))
    oa, ob = np.array(a[key]), np.array(b[key])
    yaw = oa[2] + f * ((ob[2] - oa[2] + math.pi) % (2 * math.pi) - math.pi)
    qa, qb = np.array(a['head']['now_quat']), np.array(b['head']['now_quat'])
    if qa @ qb < 0:
        qb = -qb
    q = qa + f * (qb - qa); q /= np.linalg.norm(q)
    h = dict(a['head']); h['now_quat'] = list(q)
    h['now_grav'] = list(np.array(a['head']['now_grav']) * (1 - f) + np.array(b['head']['now_grav']) * f)
    h['now_h'] = a['head']['now_h'] * (1 - f) + b['head']['now_h'] * f
    h['tof_pos'] = list(np.array(a['head']['tof_pos']) * (1 - f) + np.array(b['head']['tof_pos']) * f)
    return cam_pose(h, oa[0] + f * (ob[0] - oa[0]), oa[1] + f * (ob[1] - oa[1]), yaw, now=True)


def lab(im):
    L = cv2.cvtColor(im, cv2.COLOR_BGR2LAB).astype(np.float32); L[..., 0] *= 100 / 255; L[..., 1:] -= 128
    return L


def edges(im):
    """long edges only: median 5 + Gaussian smoothing (fine noise texture off), Canny on grey and on a/b, then only
    connected edge chains of >= MINLEN px"""
    sm = cv2.GaussianBlur(cv2.medianBlur(im, 5), (5, 5), 0)
    e = cv2.Canny(cv2.cvtColor(sm, cv2.COLOR_BGR2GRAY), 20, 60)
    L = lab(sm)
    for c in (1, 2):
        e |= cv2.Canny(np.clip(L[..., c] * 2 + 128, 0, 255).astype(np.uint8), 20, 60)
    n, lb, st, _ = cv2.connectedComponentsWithStats((e > 0).astype(np.uint8), connectivity=8)
    long_ = np.zeros(n, bool); long_[1:] = np.maximum(st[1:, cv2.CC_STAT_WIDTH], st[1:, cv2.CC_STAT_HEIGHT]) >= MINLEN
    return long_[lb]


def rot(a, b):
    ca, sa, cb, sb = math.cos(a), math.sin(a), math.cos(b), math.sin(b)
    return np.array([[ca, -sa, 0], [sa, ca, 0], [0, 0, 1]]) @ np.array([[cb, 0, sb], [0, 1, 0], [-sb, 0, cb]])


def rollm(c):
    cc, ss = math.cos(c), math.sin(c)
    return np.array([[1, 0, 0], [0, cc, -ss], [0, ss, cc]])


def true_range(C, az):
    r = np.full(len(az), np.nan)
    for k, a in enumerate(az):
        for rr in np.arange(0.05, 6, 0.01):
            i, j = int((C[0] + rr * math.cos(a) - tx0) / tres), int((C[1] + rr * math.sin(a) - ty0) / tres)
            if not (0 <= j < occ.shape[0] and 0 <= i < occ.shape[1]):
                break
            if occ[j, i]:
                r[k] = rr; break
    return r


uu, vv = np.meshgrid(np.arange(360, dtype=np.float32), np.arange(640, dtype=np.float32))
COLS = np.arange(4, 360, 8)


def analyse(i):
    n, w = fr[i]
    Ci, Ri = pose(w - LAT)
    j = None
    for jj in range(i - 1, max(-1, i - 14), -1):
        if w - fr[jj][1] > 1.5:
            break
        Cj, Rj = pose(fr[jj][1] - LAT)
        turn = abs((math.atan2(Ri[1, 0], Ri[0, 0]) - math.atan2(Rj[1, 0], Rj[0, 0]) + math.pi) % (2 * math.pi) - math.pi)
        if turn > math.radians(MAXTURN):
            break
        if np.hypot(*(Ci[:2] - Cj[:2])) >= MINB:
            j = jj; break
    if j is None:
        print(f'  skip f{n}: no partner (turn/baseline)'); return None
    imi = cv2.imread(f'{CAM}/{n:05d}.jpg'); imj = cv2.imread(f'{CAM}/{fr[j][0]:05d}.jpg')
    Ei, Ej = edges(imi), edges(imj)
    Dj = cv2.distanceTransform((~Ej).astype(np.uint8), cv2.DIST_L2, 3)
    d = pix_dir(Ri, uu.ravel(), vv.ravel()).reshape(640, 360, 3)
    down = d[..., 2] < -1e-3
    ys, xs = np.where(Ei & down)
    P = Ci + d[ys, xs] * (Ci[2] / -d[ys, xs, 2])[:, None]

    def chamfer(Rj_, idx=None):
        Q = P if idx is None else P[idx]
        uv, f_ = project(Cj, Rj_, Q)
        ok = f_ & (uv[:, 0] >= 0) & (uv[:, 0] <= 359) & (uv[:, 1] >= 0) & (uv[:, 1] <= 639)
        dist = np.full(len(Q), np.nan)
        dist[ok] = Dj[uv[ok, 1].astype(int), uv[ok, 0].astype(int)]
        return dist
    # rotation refinement on the lower-half edges (mostly floor)
    low = np.where(ys > CY)[0]
    if len(low) > 2000:
        low = low[np.linspace(0, len(low) - 1, 2000).astype(int)]
    # TFIT (fit j's shift too) tried 2026-11-28: worse (checker floor is periodic, odometry baseline is already ~0.5 cm).
    # The rotation prior is off by up to ~6 deg (head turns at 50-100 deg/s; image timing). COARSE=1: first a coarse
    # rotation (yaw, pitch, roll) from the whole blurred image at quarter scale - below the horizon assumed floor, above
    # it at infinity - by colour difference; then the floor-edge chamfer refines within +-RF deg around it.
    COARSE = int(os.environ.get('COARSE', '1')); RF = float(os.environ.get('RF', '1.5')); tfit = (0.0, 0.0)
    a0 = b0 = c0 = 0.0
    if COARSE:
        sc = 4; qu, qv = uu[::sc, ::sc], vv[::sc, ::sc]
        Li = lab(cv2.GaussianBlur(cv2.resize(imi, (90, 160), interpolation=cv2.INTER_AREA), (0, 0), 1.5))
        Lj = lab(cv2.GaussianBlur(cv2.resize(imj, (90, 160), interpolation=cv2.INTER_AREA), (0, 0), 1.5))
        dq = d[::sc, ::sc].reshape(-1, 3); dn = dq[:, 2] < -1e-3
        Pq = np.where(dn[:, None], Ci + dq * (Ci[2] / np.where(dn, -dq[:, 2], 1))[:, None], Ci + dq * 1e3)
        def pcost(Rj_):
            uv, f_ = project(Cj, Rj_, Pq)
            mx = (uv[:, 0] / sc).astype(np.float32).reshape(160, 90); my = (uv[:, 1] / sc).astype(np.float32).reshape(160, 90)
            ok = (f_.reshape(160, 90) & (mx >= 0) & (mx <= 89) & (my >= 0) & (my <= 159))
            if ok.mean() < 0.3:
                return 1e9
            W = cv2.remap(Lj, mx, my, cv2.INTER_LINEAR)
            return float(np.minimum(np.abs(W - Li).sum(-1), 40)[ok].mean())
        cb = (1e9, 0, 0, 0)
        for a in np.radians(np.arange(-RS, RS + 0.01, 1.0)):
            for b_ in np.radians(np.arange(-RS, RS + 0.01, 1.0)):
                for c in np.radians(np.arange(-2, 2.01, 1.0)):
                    v_ = pcost(Rj @ rot(a, b_) @ rollm(c))
                    if v_ < cb[0]:
                        cb = (v_, a, b_, c)
        a0, b0, c0 = cb[1:]
        Rj = Rj @ rot(0, 0) @ np.eye(3)
        Rj = Rj @ rot(a0, b0) @ rollm(c0)
    best = (1e9, 0, 0)
    if len(low) > 100:
        R_ = RF if COARSE else RS
        for a in np.radians(np.arange(-R_, R_ + 0.01, 0.25)):
            for b_ in np.radians(np.arange(-R_, R_ + 0.01, 0.25)):
                dd = chamfer(Rj @ rot(a, b_), low)
                v = np.nanmean(np.minimum(dd, 6)) if np.isfinite(dd).sum() > 50 else 1e9
                if v < best[0]:
                    best = (v, a, b_)
    if best[0] > 2.5:   # the floor edges do not line up: no evidence from this pair
        print(f'  skip f{n}: chamfer {best[0]:.2f} coarse {math.degrees(a0):.1f}/{math.degrees(b0):.1f}/{math.degrees(c0):.1f}'); return None
    best = (best[0], best[1] + a0, best[2] + b0)  # reported totals (roll c0 kept separately)
    Rj = Rj @ rot(best[1] - a0, best[2] - b0)
    # height sweep: each edge point assumed on the plane z (0 .. 0.16 m); its chamfer distance in j per plane
    ZS = [0.0, 0.01, 0.02, 0.04, 0.08, 0.12, 0.16]; ZMIN = float(os.environ.get('ZMIN', '0.03'))
    D = []
    for z in ZS:
        dz = d[ys, xs]; ok_ = Ci[2] - z > 0.02
        Pz = Ci + dz * ((Ci[2] - z) / -dz[:, 2])[:, None]
        uv, f_ = project(Cj, Rj, Pz)
        okk = f_ & (uv[:, 0] >= 0) & (uv[:, 0] <= 359) & (uv[:, 1] >= 0) & (uv[:, 1] <= 639) & ok_
        dist = np.full(len(Pz), np.nan); dist[okk] = Dj[uv[okk, 1].astype(int), uv[okk, 0].astype(int)]
        D.append(dist)
    D = np.array(D)  # (nz, n)
    cons = np.zeros((640, 360), np.int8)  # 1 low (< ZMIN), 2 standing (>= ZMIN), 0 no vote (out of view / ambiguous / no fit)
    have = ~np.isnan(D).any(0)
    fit = D <= EPS
    low_fit = fit[[k for k, z in enumerate(ZS) if z < ZMIN]].any(0)
    high_fit = fit[[k for k, z in enumerate(ZS) if z >= ZMIN]].any(0)
    best_z = np.array(ZS)[np.nanargmin(np.where(np.isnan(D), 1e9, D), 0)]
    lowv = have & low_fit & ~(high_fit & (best_z >= ZMIN) & (D[0] > EPS))
    highv = have & high_fit & ~low_fit
    # an edge that fits every plane (parallel to the motion) or none: no vote
    cons[ys[lowv & ~(high_fit & low_fit & (np.nanmax(D, 0) <= EPS))], xs[lowv & ~(high_fit & low_fit & (np.nanmax(D, 0) <= EPS))]] = 1
    cons[ys[highv], xs[highv]] = 2
    # regions: watershed seeded by flat areas
    L = lab(cv2.GaussianBlur(imi, (5, 5), 0))
    gm = np.sqrt(sum(cv2.Sobel(L[..., c], cv2.CV_32F, 1, 0) ** 2 + cv2.Sobel(L[..., c], cv2.CV_32F, 0, 1) ** 2 for c in range(3))) / 4
    flat = ((gm < GT) & ~cv2.dilate(Ei.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)).astype(np.uint8)
    nlab, lbl, st, _ = cv2.connectedComponentsWithStats(flat, connectivity=4)
    markers = np.zeros((640, 360), np.int32)
    keep = np.where(st[:, cv2.CC_STAT_AREA] >= 40)[0]
    keep = keep[keep > 0]
    for k_, c in enumerate(keep):
        markers[lbl == c] = k_ + 1
    cv2.watershed(cv2.GaussianBlur(imi, (5, 5), 0), markers)
    nreg = len(keep)
    # boundary edge votes per region: edge pixels within 2 px of the region
    standing = np.zeros(nreg + 1, bool); votes = np.zeros((nreg + 1, 2))
    above = np.zeros(nreg + 1, int)
    m = markers.copy(); m[m < 0] = 0
    np.add.at(above, m[~down], 1)
    ker = np.ones((5, 5), np.uint8)
    ey, ex = np.where(cons > 0)
    # region ids around each tested edge pixel (5x5 neighbourhood): vote for each distinct id
    # consistent edges vote for every region around them; an inconsistent edge belongs to the occluding thing: only
    # the neighbouring region that reaches highest in the image (smallest top row) gets its vote
    pad = np.pad(m, 2)
    top = np.full(nreg + 1, 10 ** 6); yy_ = np.repeat(np.arange(640), 360); np.minimum.at(top, m.ravel(), yy_)
    top[0] = 10 ** 6
    good = cons[ey, ex] == 1
    nb = np.stack([pad[ey + 2 + dy, ex + 2 + dx] for dy in range(-2, 3) for dx in range(-2, 3)], 1)
    for k_ in range(nb.shape[1]):
        np.add.at(votes, (nb[good, k_], 0), 1.0 / 25)
    bad_i = np.where(~good)[0]
    if len(bad_i):
        tops = top[nb[bad_i]]
        owner = nb[bad_i, np.argmin(tops, 1)]
        np.add.at(votes, (owner, 1), 1.0)
    area = np.bincount(m.ravel(), minlength=nreg + 1)
    for r_ in range(1, nreg + 1):
        nv = votes[r_].sum()
        if above[r_] > 0.05 * max(area[r_], 1):
            standing[r_] = True
        elif nv * 25 >= 15 and votes[r_, 1] / max(nv, 1e-9) >= SF:
            standing[r_] = True
    S = standing[m] & (m > 0)
    foot = np.full(len(COLS), -1); rng = np.full(len(COLS), np.nan)
    for k, c in enumerate(COLS):
        col = S[:, c] & down[:, c]
        # foot: the lowest standing pixel that has standing pixels (or the horizon) above it without a floor gap > 30 px
        ys_ = np.where(col)[0]
        if len(ys_):
            foot[k] = ys_.max()
            dd = d[foot[k], c]
            rng[k] = Ci[2] / -dd[2] * math.hypot(dd[0], dd[1])
    Ct, Rt = pose(w - LAT, 'truth')
    dd = pix_dir(Rt, COLS.astype(float), np.full(len(COLS), float(CY)))
    trng = true_range(Ct, np.arctan2(dd[:, 1], dd[:, 0]))
    return dict(n=n, j=j, imi=imi, imj=imj, cons=cons, markers=markers, S=S, foot=foot, rng=rng, trng=trng, Ct=Ct, Rt=Rt,
                base=float(np.hypot(*(Ci[:2] - Cj[:2]))), rc=(math.degrees(best[1]), math.degrees(best[2]), best[0]), tf=tfit)


rows = []
sel = draw if draw else list(range(20, len(fr), int(os.environ.get('STEP', '150'))))
for i in sel:
    A = analyse(i)
    if A is None:
        continue
    ok = ~np.isnan(A['rng']) & ~np.isnan(A['trng'])
    e = np.abs(A['rng'] - A['trng']) / A['trng']
    for k in range(len(COLS)):
        rows.append((A['n'], COLS[k], A['rng'][k], A['trng'][k], A['base']))
    if draw:
        vis = A['imi'].copy()
        vis[A['cons'] == 1] = (255, 255, 0); vis[A['cons'] == 2] = (0, 0, 255)
        for k, c in enumerate(COLS):
            if A['foot'][k] >= 0:
                cv2.circle(vis, (int(c), int(A['foot'][k])), 3, (0, 255, 0), -1)
            if not np.isnan(A['trng'][k]):
                a = math.atan2(*(pix_dir(A['Rt'], np.array([float(c)]), np.array([CY]))[0][[1, 0]]))
                Pt = np.array([[A['Ct'][0] + A['trng'][k] * math.cos(a), A['Ct'][1] + A['trng'][k] * math.sin(a), 0.0]])
                uv, f_ = project(A['Ct'], A['Rt'], Pt)
                if f_[0]:
                    cv2.circle(vis, (int(uv[0, 0]), int(uv[0, 1])), 4, (255, 0, 255), 1)
        rng_ = np.random.default_rng(0); colr = rng_.integers(40, 255, (A['markers'].max() + 2, 3)).astype(np.uint8)
        segv = colr[np.clip(A['markers'], 0, None)]; segv[A['markers'] < 0] = 0
        sv = A['imi'].copy() // 3; sv[A['S']] = (0, 160, 255)
        out = np.hstack([vis, A['imj'], segv, sv])
        cv2.putText(out, f'f{A["n"]} vs f{fr[A["j"]][0]} base {A["base"]:.2f} m rot {A["rc"][0]:.2f}/{A["rc"][1]:.2f} deg chamfer {A["rc"][2]:.1f}; foot err median {np.nanmedian(e[ok]) * 100 if ok.any() else -1:.0f}%', (4, 14), 0, 0.42, (0, 255, 255), 1)
        cv2.imwrite(f'con2_s{seed}_f{A["n"]}.jpg', out)
    print(f'f{A["n"]}: shift {A["tf"][0]*100:.1f}/{A["tf"][1]*100:.1f} cm base {A["base"]:.2f} rot {A["rc"][0]:.2f}/{A["rc"][1]:.2f} chamfer {A["rc"][2]:.2f}; feet {int((~np.isnan(A["rng"])).sum())}/{len(COLS)}, '
          f'rel err median {np.nanmedian(e[ok]) * 100 if ok.any() else -1:.0f}%, within 15% {np.mean(e[ok] < 0.15) * 100 if ok.any() else 0:.0f}%', flush=True)
P = np.array(rows, float)
np.savez(f'con2_s{seed}{os.environ.get("TAG", "")}.npz', P=P)
ok = ~np.isnan(P[:, 2]) & ~np.isnan(P[:, 3]); e = np.abs(P[ok, 2] - P[ok, 3]) / P[ok, 3]
print(f'ALL: columns {len(P)}, foot found {np.mean(~np.isnan(P[:, 2])) * 100:.0f}%, rel err median {np.median(e) * 100:.0f}%, within 10% {np.mean(e < 0.1) * 100:.0f}%, '
      f'within 20% {np.mean(e < 0.2) * 100:.0f}%; ratio found/true pct {np.percentile(P[ok, 2] / P[ok, 3], [10, 25, 50, 75, 90]).round(2).tolist()}')
