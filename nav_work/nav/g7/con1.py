"""con1.py SEED [N...]: step G concepts, stage 1 (user 2026-11-28: compare abstracted concepts; use walking parallax
for distance and segmentation). Floor vs standing things by ground-plane parallax: frame i and an earlier frame j
(>= MINB m camera travel or >= 8 deg turn, within 1.2 s); the relative camera pose from odometry + logged head pose
(no truth). Every pixel of i whose ray meets the floor is projected through the floor plane into j; colour agreement
(dE < TH after 3x3 smoothing) = consistent with floor. Per column, the foot = lowest row of the first run of >= RUN px
that is NOT floor-consistent, scanning upward; its floor distance = range of that standing thing.
Check: true range per column from the true map (truth pose), errors per frame. N given: draw chk images.
Prints per-frame stats; writes con1_sSEED.npz (frame, column, foot range, true range)."""
import sys, os, json, math, numpy as np, cv2
sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/g7')
from cam import cam_pose, pix_dir, project, F, CX, CY
seed = int(sys.argv[1]); draw = [int(x) for x in sys.argv[2:]]
TH = float(os.environ.get('TH', '12')); RUN = int(os.environ.get('RUN', '16')); MINB = float(os.environ.get('MINB', '0.10'))
CAM = f'/Users/samsung-pc/MicroduckLab/vision-sim/data/stepG_cam3/s{seed}'
T = np.load('/Users/samsung-pc/MicroduckLab/vision-sim/debug/design_053/truth_map.npz')
occ, tres, tx0, ty0 = T['occ'].astype(bool), float(T['res']), float(T['x0']), float(T['y0'])
R = [json.loads(l) for l in open(f'/Users/samsung-pc/MicroduckLab/nav_work/nav/g/gx3_s{seed}.jsonl') if l.startswith('{"d_odom')]
R = [r for r in R if 'head' in r]; wall = np.array([r['wall'] for r in R])
idx = [l.split() for l in open(f'{CAM}/index.txt')]
fr = []
for n, w in idx:
    k = int(np.argmin(abs(wall - float(w))))
    if abs(wall[k] - float(w)) < 0.1:
        fr.append((int(n), float(w), R[k]))


def lab(im):
    L = cv2.cvtColor(cv2.blur(im, (3, 3)), cv2.COLOR_BGR2LAB).astype(np.float32); L[..., 0] *= 100 / 255; L[..., 1:] -= 128
    return L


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


LAT = float(os.environ.get('LAT', '0.05'))


def pose(w):
    """odometry + head pose ('now' fields) interpolated between the log rows around wall time w"""
    k = int(np.clip(np.searchsorted(wall, w), 1, len(wall) - 1)); a, b = R[k - 1], R[k]
    f = float(np.clip((w - wall[k - 1]) / max(wall[k] - wall[k - 1], 1e-6), 0, 1))
    PK = os.environ.get('POSE', 'odom'); oa, ob = np.array(a[PK]), np.array(b[PK])
    yaw = oa[2] + f * ((ob[2] - oa[2] + math.pi) % (2 * math.pi) - math.pi)
    qa, qb = np.array(a['head']['now_quat']), np.array(b['head']['now_quat'])
    if qa @ qb < 0: qb = -qb
    q = qa + f * (qb - qa); q /= np.linalg.norm(q)
    h = dict(a['head']); h['now_quat'] = list(q)
    h['now_grav'] = list(np.array(a['head']['now_grav']) * (1 - f) + np.array(b['head']['now_grav']) * f)
    h['now_h'] = a['head']['now_h'] * (1 - f) + b['head']['now_h'] * f
    h['tof_pos'] = list(np.array(a['head']['tof_pos']) * (1 - f) + np.array(b['head']['tof_pos']) * f)
    return cam_pose(h, oa[0] + f * (ob[0] - oa[0]), oa[1] + f * (ob[1] - oa[1]), yaw, now=True)

uu, vv = np.meshgrid(np.arange(360, dtype=np.float32), np.arange(640, dtype=np.float32))
COLS = np.arange(4, 360, 8)


def analyse(i):
    n, w, r = fr[i]
    Ci, Ri = pose(w - LAT)
    # earlier frame with enough baseline
    j = None
    for jj in range(i - 1, max(-1, i - 14), -1):
        Cj, Rj = pose(fr[jj][1] - LAT)
        turn = abs(math.atan2(Ri[1, 0], Ri[0, 0]) - math.atan2(Rj[1, 0], Rj[0, 0]) + math.pi) % (2 * math.pi) - math.pi
        turn = abs(turn)
        if w - fr[jj][1] > 1.5:
            break
        if np.hypot(*(Ci[:2] - Cj[:2])) >= MINB:
            j = jj; break
    if j is None:
        return None
    imi = cv2.imread(f'{CAM}/{n:05d}.jpg'); imj = cv2.imread(f'{CAM}/{fr[j][0]:05d}.jpg')
    Li, Lj = lab(imi), lab(imj)
    # the logged head pose and the camera frame differ by tens of ms: refine j's rotation (yaw, pitch, roll about the
    # camera axes, +-REFD deg) by floor agreement on a coarse pixel grid below the horizon
    REFD = float(os.environ.get('REFD', '0'))
    if REFD > 0:
        gm = sum(np.abs(cv2.Sobel(Li[..., c], cv2.CV_32F, 1, 0)) + np.abs(cv2.Sobel(Li[..., c], cv2.CV_32F, 0, 1)) for c in range(3))
        sv, su = np.where(gm > 30); su, sv = su.astype(np.float32), sv.astype(np.float32)
        if len(su) > 4000:
            k_ = np.linspace(0, len(su) - 1, 4000).astype(int); su, sv = su[k_], sv[k_]
        ds = pix_dir(Ri, su, sv); dn = ds[:, 2] < -0.05
        su, sv, ds = su[dn], sv[dn], ds[dn]
        Ps = Ci + ds * (Ci[2] / -ds[:, 2])[:, None]
        Lis = Li[sv.astype(int), su.astype(int)]
        def cost(Rj_):
            uv, f_ = project(Cj, Rj_, Ps)
            ok = f_ & (uv[:, 0] >= 0) & (uv[:, 0] <= 359) & (uv[:, 1] >= 0) & (uv[:, 1] <= 639)
            if ok.sum() < 50:
                return 1e9
            c = Lj[uv[ok, 1].astype(int), uv[ok, 0].astype(int)]
            return float(np.mean(np.minimum(np.linalg.norm(Lis[ok] - c, axis=1), 40)))
        def rot(a, b, c):
            ca, sa, cb, sb, cc, sc = math.cos(a), math.sin(a), math.cos(b), math.sin(b), math.cos(c), math.sin(c)
            Rz = np.array([[ca, -sa, 0], [sa, ca, 0], [0, 0, 1]]); Ry = np.array([[cb, 0, sb], [0, 1, 0], [-sb, 0, cb]]); Rx = np.array([[1, 0, 0], [0, cc, -sc], [0, sc, cc]])
            return Rz @ Ry @ Rx
        best = (cost(Rj), 0, 0, 0)
        for step in (1.0, 0.25):
            b0 = best
            for a in np.arange(-REFD if step == 1 else -1, (REFD if step == 1 else 1) + 1e-9, step):
                for b in np.arange(-3 if step == 1 else -1, (3 if step == 1 else 1) + 1e-9, step):
                    for c in ((0,) if step == 1 else (-0.5, 0, 0.5)):
                        aa, bb, cc_ = (a, b, c) if step == 1 else (b0[1] + a, b0[2] + b, b0[3] + c)
                        v = cost(Rj @ rot(*np.radians([aa, bb, cc_])))
                        if v < best[0]:
                            best = (v, aa, bb, cc_)
        Rj = Rj @ rot(*np.radians(best[1:]))
        refine = best
    else:
        refine = (0, 0, 0, 0)
    def warp(Rj_):
        d = pix_dir(Ri, uu.ravel(), vv.ravel())
        down = d[:, 2] < -1e-3
        t = np.where(down, Ci[2] / np.maximum(-d[:, 2], 1e-6), np.nan)
        P = Ci + d * t[:, None]
        uv, front = project(Cj, Rj_, np.nan_to_num(P))
        mx = np.where(down & front, uv[:, 0], -1).reshape(640, 360).astype(np.float32)
        my = np.where(down & front, uv[:, 1], -1).reshape(640, 360).astype(np.float32)
        Wj = cv2.remap(Lj, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(-999, 0, 0))
        valid = (mx >= 0) & (mx <= 359) & (my >= 0) & (my <= 639) & down.reshape(640, 360)
        return Wj, valid
    gi = np.clip(Li[..., 0] * 2.55, 0, 255).astype(np.uint8)
    gmi = np.abs(cv2.Sobel(gi, cv2.CV_32F, 1, 0)) + np.abs(cv2.Sobel(gi, cv2.CV_32F, 0, 1))
    def flow(Wj, valid):
        gw = np.clip(np.where(valid, Wj[..., 0], Li[..., 0]) * 2.55, 0, 255).astype(np.uint8)
        return cv2.calcOpticalFlowFarneback(gw, gi, None, 0.5, 3, 21, 3, 5, 1.1, 0)
    # residual global rotation (the image time vs the pose time): median residual flow on textured lower-half floor
    # pixels -> yaw / pitch correction of frame j, twice
    rc = [0.0, 0.0]
    for it in range(2):
        Wj, valid = warp(Rj)
        fl = flow(Wj, valid)
        m = valid & (gmi > 40); m[:int(CY), :] = False
        if m.sum() < 300:
            break
        dx, dy = float(np.median(fl[..., 0][m])), float(np.median(fl[..., 1][m]))
        a, b = math.atan(dx / F), math.atan(dy / F)
        # image right = camera -y: a right shift of the warped image means j looked further left -> rotate about z
        Rz = np.array([[1, 0, 0], [0, math.cos(a), -math.sin(a)], [0, math.sin(a), math.cos(a)]])  # about camera x? no: see below
        ca, sa, cb, sb = math.cos(a), math.sin(a), math.cos(b), math.sin(b)
        Ryaw = np.array([[ca, -sa, 0], [sa, ca, 0], [0, 0, 1]])      # about camera z (up)
        Rpit = np.array([[cb, 0, sb], [0, 1, 0], [-sb, 0, cb]])      # about camera y (left)
        best = None
        for sy in (1, -1):
            for sp in (1, -1):
                Rt_ = Rj @ np.linalg.matrix_power(Ryaw, 1) if sy == 1 else Rj @ Ryaw.T
                Rt_ = Rt_ @ (Rpit if sp == 1 else Rpit.T)
                W2, v2 = warp(Rt_)
                f2 = flow(W2, v2); m2 = v2 & (gmi > 40); m2[:int(CY), :] = False
                if m2.sum() < 300:
                    continue
                c = float(np.median(np.hypot(f2[..., 0][m2], f2[..., 1][m2])))
                if best is None or c < best[0]:
                    best = (c, Rt_, sy, sp)
        if best is None:
            break
        Rj = best[1]; rc[0] += best[2] * math.degrees(a); rc[1] += best[3] * math.degrees(b)
    Wj, valid = warp(Rj)
    fl = flow(Wj, valid)
    FT = float(os.environ.get('FT', '6'))
    resid = np.hypot(fl[..., 0], fl[..., 1])
    dE = np.linalg.norm(Li - Wj, axis=2)
    notfloor = valid & (resid > FT) & (dE > TH)
    refine = (float(np.median(resid[valid & (gmi > 40)])) if (valid & (gmi > 40)).any() else -1, rc[0], rc[1], 0.0)
    dfull = pix_dir(Ri, uu.ravel(), vv.ravel()); up = (dfull[:, 2] >= -1e-3).reshape(640, 360)
    unk = ~valid & ~up   # a downward ray whose floor point frame j did not see: no evidence either way
    foot = np.full(len(COLS), -1); rng = np.full(len(COLS), np.nan)
    for k, c in enumerate(COLS):
        col = notfloor[:, c] | up[:, c]  # rays at or above the horizon cannot meet the floor
        run = 0
        for y in range(639, -1, -1):
            if unk[y, c]:  # no evidence: neither extends nor breaks the run
                continue
            run = run + 1 if col[y] else 0
            if run >= RUN:
                foot[k] = y + RUN - 1; break
        if foot[k] >= 0:
            dd = pix_dir(Ri, np.array([float(c)]), np.array([float(foot[k])]))[0]
            if dd[2] < -1e-3:
                rng[k] = Ci[2] / -dd[2] * math.hypot(dd[0], dd[1])
    # truth: true camera pose (truth position/heading), range along each column's azimuth (centre row)
    tr = r['truth']; Ct, Rt = cam_pose(r['head'], tr[0], tr[1], tr[2])
    dd = pix_dir(Rt, COLS.astype(float), np.full(len(COLS), float(CY)))
    az = np.arctan2(dd[:, 1], dd[:, 0])
    trng = true_range(Ct, az)
    return dict(i=i, j=j, n=n, imi=imi, imj=imj, Wj=Wj, dE=dE, valid=valid, notfloor=notfloor, foot=foot, rng=rng, trng=trng,
                Ct=Ct, Rt=Rt, base=float(np.hypot(*(Ci[:2] - Cj[:2]))), refine=refine)


def toim(L):
    S = L.copy(); S[..., 0] *= 255 / 100; S[..., 1:] += 128
    return cv2.cvtColor(np.clip(S, 0, 255).astype(np.uint8), cv2.COLOR_LAB2BGR)


rows = []
sel = draw if draw else list(range(20, len(fr), int(os.environ.get('STEP', '40'))))
for i in sel:
    A = analyse(i)
    if A is None:
        continue
    ok = ~np.isnan(A['rng']) & ~np.isnan(A['trng'])
    e = np.abs(A['rng'] - A['trng']) / A['trng']
    for k in range(len(COLS)):
        rows.append((i, COLS[k], A['rng'][k], A['trng'][k], A['base']))
    if draw:
        vis = A['imi'].copy()
        for k, c in enumerate(COLS):
            if A['foot'][k] >= 0:
                cv2.circle(vis, (int(c), int(A['foot'][k])), 3, (0, 255, 0), -1)
            if not np.isnan(A['trng'][k]) and A['trng'][k] < 6:
                a = math.atan2(*(pix_dir(A['Rt'], np.array([float(c)]), np.array([CY]))[0][[1, 0]]))
                P = A['Ct'] + np.array([A['trng'][k] * math.cos(a), A['trng'][k] * math.sin(a), -A['Ct'][2]])
                P[2] = 0
                uv, f_ = project(A['Ct'], A['Rt'], P[None])
                if f_[0]:
                    cv2.circle(vis, (int(uv[0, 0]), int(uv[0, 1])), 3, (0, 0, 255), 1)
        nf = np.zeros_like(A['imi']); nf[A['notfloor']] = (255, 255, 255); nf[~A['valid']] = (90, 0, 90)
        out = np.hstack([vis, A['imj'], toim(np.where(A['Wj'][..., :1] < -500, 0, A['Wj'])), nf])
        cv2.putText(out, f'f{A["n"]} vs f{fr[A["j"]][0]} base {A["base"]:.2f} m; foot range err median {np.nanmedian(e[ok]) * 100 if ok.any() else -1:.0f}%', (4, 14), 0, 0.45, (0, 255, 255), 1)
        cv2.imwrite(f'con1_s{seed}_f{A["n"]}.jpg', out)
    print(f'f{A["n"]}: refine yaw/pitch/roll {A["refine"][1]:.2f} {A["refine"][2]:.2f} {A["refine"][3]:.2f} deg (floor dE {A["refine"][0]:.1f}); base {A["base"]:.2f} m, columns with foot {int((~np.isnan(A["rng"])).sum())}/{len(COLS)}, '
          f'with both {int(ok.sum())}, rel err median {np.nanmedian(e[ok]) * 100 if ok.any() else -1:.0f}%, within 15% {np.mean(e[ok] < 0.15) * 100 if ok.any() else 0:.0f}%', flush=True)
P = np.array(rows, float)
np.savez(f'con1_s{seed}{os.environ.get("TAG", "")}.npz', P=P)
ok = ~np.isnan(P[:, 2]) & ~np.isnan(P[:, 3])
e = np.abs(P[ok, 2] - P[ok, 3]) / P[ok, 3]
print(f'ALL: columns {len(P)}, foot found {np.mean(~np.isnan(P[:, 2])) * 100:.0f}%, both {ok.sum()}, rel err median {np.median(e) * 100:.0f}%, '
      f'within 10% {np.mean(e < 0.1) * 100:.0f}%, within 20% {np.mean(e < 0.2) * 100:.0f}%; true range < 3 m: within 10% {np.mean(e[P[ok, 3] < 3] < 0.1) * 100:.0f}%')
