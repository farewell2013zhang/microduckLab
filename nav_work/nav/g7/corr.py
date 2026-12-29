"""corr.py SEED: step G scenario 1/3 test - pose correction from vertical-edge bearings over a small window
(user plan 2026-11-28). Map things = corners of the occupancy outline (Douglas-Peucker vertices, 3 cm, turn > 30 deg).
Window: NW frames spaced WS apart ending at anchor i; their camera poses from odometry, placed in the world by the
anchor's true pose plus a drift (dx, dy, dyaw) about the anchor (|d| <= 0.5 m, |yaw| <= 20 deg, random).
Search the correction (dx, dy, dyaw) on a grid, score = number of (map corner, image edge) bearing pairs within TOL deg
(each visible map corner counts once), then least squares on the matched bearings. Reports error before/after."""
import sys, os, math, numpy as np, cv2
ARGV = sys.argv[:]; sys.argv = [ARGV[0], ARGV[1]]
exec(open('/Users/samsung-pc/MicroduckLab/nav_work/nav/g7/vert.py').read().split('\ndraw = [int(x)')[0])
NW = int(os.environ.get('NW', '6')); WS = int(os.environ.get('WS', '5')); TOL = float(os.environ.get('TOL', '0.75'))
NDR = int(os.environ.get('NDR', '3')); MAPF = os.environ.get('MAPF', 'truth')
RT = float(os.environ.get('RT', '0.4')); MISS = float(os.environ.get('MISS', '0.5'))
HF = math.degrees(math.atan(180 / F)) - 1.0


def map_corners(occ_, res, x0, y0):
    cs, _ = cv2.findContours(occ_.astype(np.uint8), cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
    V = []
    for c in cs:
        if len(c) < 8:
            continue
        ap = cv2.approxPolyDP(c, 3, True)[:, 0].astype(float)
        n_ = len(ap)
        for q in range(n_):
            v1, v2 = ap[q] - ap[q - 1], ap[(q + 1) % n_] - ap[q]
            ang = math.degrees(math.acos(np.clip(v1 @ v2 / (np.linalg.norm(v1) * np.linalg.norm(v2) + 1e-9), -1, 1)))
            if ang > 30:
                V.append((x0 + (ap[q][0] + 0.5) * res, y0 + (ap[q][1] + 0.5) * res))
    return np.array(V)


MV = map_corners(occ, tres, tx0, ty0)
print('map corners', len(MV), flush=True)
occd = cv2.dilate(occ.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)


def visible(C, V):
    """vertices with a clear line of sight from C (vectorised: samples every 2 cm from 5 cm out to 5 cm short)"""
    dv = V - C[:2]; L = np.hypot(dv[:, 0], dv[:, 1])
    t = np.arange(0.05, 5.0, 0.02)
    ok = L < 5.0
    px = ((C[0] + dv[:, :1] / L[:, None] * t[None] - tx0) / tres).astype(int)
    py = ((C[1] + dv[:, 1:] / L[:, None] * t[None] - ty0) / tres).astype(int)
    use = t[None] < (L[:, None] - 0.05)
    inb = (px >= 0) & (px < occ.shape[1]) & (py >= 0) & (py < occ.shape[0])
    hit = np.zeros(px.shape, bool); hit[inb] = occ[py[inb], px[inb]]
    return ok & ~(hit & use).any(1) & ~(use & ~inb).any(1)


def se2(C, R, anc, dx, dy, dth):
    c, s = math.cos(dth), math.sin(dth); Rz = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
    C2 = C.copy(); C2[:2] = anc + (Rz[:2, :2] @ (C[:2] - anc)) + np.array([dx, dy])
    return C2, Rz @ R


rng = np.random.default_rng(int(ARGV[2]) if len(ARGV) > 2 else 0)
res = []
for i in range(20 + WS * NW, len(fr), int(os.environ.get('STEP', '200'))):
    idx = [i - WS * k for k in range(NW)][::-1]
    Co, Ro, Ct_, Rt_ = [], [], None, None
    for k in idx:
        C_, R_ = pose(fr[k][1] - LAT, 'odom'); Co.append(C_); Ro.append(R_)
    Ct_, Rt_ = pose(fr[i][1] - LAT, 'truth')
    # place the odometry window by the anchor's true pose (exact start), so drift is only what we add
    yo = math.atan2(Ro[-1][1, 0], Ro[-1][0, 0]); yt = math.atan2(Rt_[1, 0], Rt_[0, 0])
    base = [se2(Co[k], Ro[k], Co[-1][:2], *(Ct_[:2] - Co[-1][:2]), yt - yo) for k in range(NW)]
    anc = base[-1][0][:2].copy()
    # image edges per frame in camera terms: azimuth relative to the frame's own heading (yaw-free)
    IEk = []
    for k, (C_, R_) in zip(idx, base):
        im = cv2.imread(f'{CAM}/{fr[k][0]:05d}.jpg')
        h = math.degrees(math.atan2(R_[1, 0], R_[0, 0]))
        row = []
        for e in image_edges(im, R_):
            dd_ = pix_dir(R_, np.array([e[5]]), np.array([float(e[2])]))[0]
            rg = C_[2] / -dd_[2] * math.hypot(dd_[0], dd_[1]) if dd_[2] < -0.02 and e[2] < 630 else np.nan
            row.append((wrap(e[0] - h), rg))
        IEk.append(np.array(row).reshape(-1, 2))
    for dr in range(NDR):
        r_ = 0.5 * math.sqrt(rng.random()); a_ = rng.random() * 2 * math.pi
        drift = (r_ * math.cos(a_), r_ * math.sin(a_), math.radians(rng.uniform(-20, 20)))
        est = [se2(C_, R_, anc, *drift) for C_, R_ in base]

        vcache = {}

        def score(cx, cy, cth, want_pairs=False):
            n_ = 0; sq = 0.0; pairs = []
            for k, (C_, R_) in enumerate(est):
                C2, R2 = se2(C_, R_, anc + np.array(drift[:2]), cx, cy, cth)
                h = math.degrees(math.atan2(R2[1, 0], R2[0, 0]))
                dv = MV - C2[:2]; az = np.degrees(np.arctan2(dv[:, 1], dv[:, 0])); rel = wrap(az - h)
                key = (k, round(C2[0], 3), round(C2[1], 3))
                if key not in vcache:
                    vcache[key] = visible(C2, MV)
                inf = (np.abs(rel) < HF) & vcache[key]
                if not inf.any() or len(IEk[k]) == 0:
                    continue
                cand = np.where(inf)[0]
                rp = np.hypot(dv[cand, 0], dv[cand, 1])
                ea, er = IEk[k][:, 0], IEk[k][:, 1]
                # range check: an image edge with a foot must agree with the predicted range within RT (log ratio)
                rok = np.isnan(er)[None, :] | (np.log(np.maximum(rp[:, None], 1e-3) / np.where(np.isnan(er), 1, er)[None, :]) < RT)  # one-sided: an edge cut short above its foot reads too far
                dd = wrap(rel[cand][:, None] - ea[None, :]); dd = np.where(rok, dd, 99.0); j_ = np.argmin(np.abs(dd), 1)
                dmin = dd[np.arange(len(cand)), j_]
                good = np.abs(dmin) < TOL
                n_ -= MISS * ((~good) & (rp < 3.0)).sum()
                if want_pairs:
                    for q in np.where(good)[0]:
                        pairs.append((k, cand[q], IEk[k][j_[q], 0]))
                n_ += good.sum(); sq += (dmin[good] ** 2).sum()
            return (n_, -sq, pairs) if want_pairs else (n_, -sq)
        # coarse grid on the correction (visibility ignored for speed), then visibility-checked rescoring of the top 10
        cands = []
        for cth in np.radians(np.arange(-22, 22.01, 1.0)):
            for cx in np.arange(-0.6, 0.601, 0.1):
                for cy in np.arange(-0.6, 0.601, 0.1):
                    cands.append((score(cx, cy, cth), cx, cy, cth))
        cands.sort(key=lambda c: c[0], reverse=True)
        top = []
        for c in cands[:10]:
            s_ = score(c[1], c[2], c[3], True); top.append((s_[0], s_[1], c[1], c[2], c[3], s_[2]))
        top.sort(key=lambda t: (t[0], t[1]), reverse=True)
        nbest, _, cx, cy, cth, pairs = top[0]
        tru = score(-drift[0], -drift[1], -drift[2])
        second = top[1][0] if len(top) > 1 else 0
        # least squares on the matched bearings (Gauss-Newton, 5 iterations), re-matching each time
        p = np.array([cx, cy, cth]); p_grid = p.copy(); s_grid = score(*p)
        for it in range(5):
            s_ = score(*p, True); pairs = s_[2]
            if len(pairs) < 3:
                break
            Jr = []
            for k, m, e in pairs:
                def resid(pp):
                    C2, R2 = se2(est[k][0], est[k][1], anc + np.array(drift[:2]), *pp)
                    h = math.degrees(math.atan2(R2[1, 0], R2[0, 0]))
                    dv = MV[m] - C2[:2]
                    return wrap(math.degrees(math.atan2(dv[1], dv[0])) - h - e)
                r0 = resid(p); g = [(resid(p + np.eye(3)[q] * 1e-4) - r0) / 1e-4 for q in range(3)]
                Jr.append((g, r0))
            J = np.array([g for g, _ in Jr]); r = np.array([r0 for _, r0 in Jr])
            stp_ = np.linalg.lstsq(J, r, rcond=None)[0]
            stp_ *= min(1.0, 0.1 / max(np.hypot(stp_[0], stp_[1]), 1e-9), math.radians(3) / max(abs(stp_[2]), 1e-9))
            p = p - stp_
        if score(*p) < s_grid or np.hypot(p[0] - p_grid[0], p[1] - p_grid[1]) > 0.2:
            p = p_grid
        # error after: corrected pose of the anchor vs its true pose
        Cf, Rf = se2(*est[-1], anc + np.array(drift[:2]), *p)
        e_pos = float(np.hypot(*(Cf[:2] - base[-1][0][:2]))); e_yaw = abs(wrap(math.degrees(math.atan2(Rf[1, 0], Rf[0, 0]) - math.atan2(base[-1][1][1, 0], base[-1][1][0, 0]))))
        res.append((fr[i][0], math.hypot(*drift[:2]), abs(math.degrees(drift[2])), e_pos, e_yaw, nbest, second, sum(len(x) for x in IEk)))
        print(f'f{fr[i][0]} drift {math.hypot(*drift[:2]):.2f} m {math.degrees(drift[2]):+.1f} deg -> after {e_pos:.2f} m {e_yaw:.1f} deg; matches {nbest} (2nd {second}), image edges {sum(len(x) for x in IEk)}; at the true correction {tru[0]}', flush=True)
A = np.array(res); np.save(f'corr_s{ARGV[1]}{os.environ.get("TAG", "")}.npy', A)
good = (A[:, 3] < 0.15) & (A[:, 4] < 3)
print(f'ALL {len(A)}: corrected (< 15 cm, < 3 deg) {good.mean() * 100:.0f}%; worse than before {np.mean(A[:, 3] > A[:, 1]) * 100:.0f}%; '
      f'after pos median {np.median(A[:, 3]):.2f} m, yaw median {np.median(A[:, 4]):.1f} deg')
