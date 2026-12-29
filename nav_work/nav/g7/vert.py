"""vert.py SEED [i...]: step G things list v0 - bearings of vertical edges (user OK 2026-11-28: bearings first, range coarse).
Image: edge pixels whose line runs toward the vertical vanishing point; grouped by world azimuth (a vertical world line
has one azimuth along its whole length); runs >= VLEN px -> a vertical edge (azimuth, rows, top above horizon?).
Map: truth occupancy ray-cast from the camera (POSE, default truth) over the field of view; range jumps > JUMP m ->
silhouette edges (bearing of the nearer side). Match each map edge to the nearest image edge within MAXD deg.
Prints per frame the common offset (median diff) and the spread after removing it; draws frames listed."""
import sys, os, math, numpy as np, cv2
ARGV = sys.argv[:]; sys.argv = [ARGV[0], ARGV[1]]
os.environ.setdefault('POSE', 'truth')
exec(open('/Users/samsung-pc/MicroduckLab/nav_work/nav/g7/con2.py').read().split('\nrows = []')[0])
VLEN = int(os.environ.get('VLEN', '30')); JUMP = float(os.environ.get('JUMP', '0.15')); MAXD = float(os.environ.get('MAXD', '3'))
ANG = float(os.environ.get('ANG', '12'))


def image_edges(im, Rw):
    E = edges(im)
    sm = cv2.GaussianBlur(cv2.medianBlur(im, 5), (5, 5), 0); L = lab(sm)
    gx = sum(cv2.Sobel(L[..., c], cv2.CV_32F, 1, 0) * (1 if c == 0 else 0.5) for c in range(3))
    gy = sum(cv2.Sobel(L[..., c], cv2.CV_32F, 0, 1) * (1 if c == 0 else 0.5) for c in range(3))
    # magnitude-weighted: use |g| from all channels for direction (sign-free via doubled angle is overkill; use channel 0 + ab)
    dc = Rw.T @ np.array([0, 0, 1.0])
    vp = np.array([CX - F * dc[1] / dc[0], CY - F * dc[2] / dc[0]]) if abs(dc[0]) > 1e-6 else None
    ys, xs = np.where(E)
    lx, ly = vp[0] - xs, vp[1] - ys; ln = np.hypot(lx, ly); lx, ly = lx / ln, ly / ln
    g = np.hypot(gx[ys, xs], gy[ys, xs]) + 1e-6
    cosang = np.abs(gx[ys, xs] * lx + gy[ys, xs] * ly) / g   # gradient along the line direction -> not this line
    ok = cosang < math.sin(math.radians(ANG))
    ys, xs = ys[ok], xs[ok]
    d = pix_dir(Rw, xs.astype(float), ys.astype(float))
    az = np.degrees(np.arctan2(d[:, 1], d[:, 0]))
    up = d[:, 2] > 0
    # group by azimuth bins 0.2 deg, longest contiguous run in rows (gaps <= 4)
    b = np.round(az / 0.2).astype(int); out = []
    for k in np.unique(b):
        sel = np.where(np.abs(b - k) <= 1)[0]
        rr = np.sort(np.unique(ys[sel]))
        if len(rr) < VLEN:
            continue
        br = np.where(np.diff(rr) > 4)[0]
        st = np.r_[0, br + 1]; en = np.r_[br, len(rr) - 1]
        L_ = rr[en] - rr[st]; m = np.argmax(L_)
        if L_[m] >= VLEN:
            s2 = sel[(ys[sel] >= rr[st[m]]) & (ys[sel] <= rr[en[m]])]
            out.append((float(np.median(az[s2])), int(rr[st[m]]), int(rr[en[m]]), int(L_[m]), bool(up[s2].any()), float(np.median(xs[s2])), np.polyfit(ys[s2].astype(float), xs[s2].astype(float), 1) if len(s2) > 5 else np.array([0.0, float(np.median(xs[s2]))])))
    out.sort(key=lambda o: -o[3]); keep = []
    for o in out:   # non-max suppression +-0.8 deg
        if all(abs(o[0] - k[0]) > 0.8 for k in keep):
            keep.append(o)
    return sorted(keep)


def map_edges(C, Rw):
    hc = Rw[:, 0]; a0 = math.degrees(math.atan2(hc[1], hc[0]))
    azs = np.arange(a0 - 24, a0 + 24, 0.1)
    r = true_range(C, np.radians(azs)); r = np.where(np.isnan(r), 6.0, r)
    out = []
    for k in range(len(azs) - 1):
        if abs(r[k + 1] - r[k]) > JUMP:
            near = k if r[k] < r[k + 1] else k + 1
            out.append((float(azs[near] + (0.05 if near == k else -0.05)), float(min(r[k], r[k + 1])), float(max(r[k], r[k + 1]))))
    # corners: per continuous outline piece (no jump), simplify the hit points to a polyline (Douglas-Peucker, DPE m);
    # interior vertices turning by > CORN deg are corners
    CORN = float(os.environ.get('CORN', '30')); DPE = float(os.environ.get('DPE', '0.03'))
    px, py = C[0] + r * np.cos(np.radians(azs)), C[1] + r * np.sin(np.radians(azs))
    cut = np.r_[0, np.where(np.abs(np.diff(r)) > JUMP)[0] + 1, len(r)]
    for s0, s1 in zip(cut[:-1], cut[1:]):
        if s1 - s0 < 5 or r[s0] >= 6:
            continue
        pts = (np.stack([px[s0:s1], py[s0:s1]], 1) * 1000).astype(np.float32).reshape(-1, 1, 2)
        ap = cv2.approxPolyDP(pts, DPE * 1000, False)[:, 0] / 1000.0
        for q in range(1, len(ap) - 1):
            v1, v2 = ap[q] - ap[q - 1], ap[q + 1] - ap[q]
            ang = math.degrees(math.acos(np.clip(v1 @ v2 / (np.linalg.norm(v1) * np.linalg.norm(v2) + 1e-9), -1, 1)))
            if ang > CORN:
                out.append((math.degrees(math.atan2(ap[q][1] - C[1], ap[q][0] - C[0])), float(np.hypot(*(ap[q] - C[:2]))), 0.0))
    # keep only inside the image width
    res = []
    for o in out:
        dd = np.array([math.cos(math.radians(o[0])), math.sin(math.radians(o[0])), 0.0]) @ Rw
        if dd[0] > 0 and 0 <= CX - F * dd[1] / dd[0] <= 359:
            res.append(o)
    return res


def wrap(x):
    return (x + 180) % 360 - 180


draw = [int(x) for x in ARGV[2:]]
sel = draw if draw else list(range(20, len(fr), int(os.environ.get('STEP', '50'))))
allr = []
for i in sel:
    n, w = fr[i]; C, Rw = pose(w - LAT)
    im = cv2.imread(f'{CAM}/{n:05d}.jpg')
    IE = image_edges(im, Rw); ME = map_edges(C, Rw)
    diffs = []
    for m in ME:
        if not IE:
            break
        dz = [wrap(e[0] - m[0]) for e in IE]; k = int(np.argmin(np.abs(dz)))
        diffs.append(dz[k] if abs(dz[k]) <= MAXD else np.nan)
    diffs = np.array(diffs)
    hit = ~np.isnan(diffs)
    off = float(np.median(diffs[hit])) if hit.any() else np.nan
    spread = float(np.median(np.abs(diffs[hit] - off))) if hit.sum() > 1 else np.nan
    yr = []
    for t_ in (w - LAT + 0.05, w - LAT - 0.05):
        _, R_ = pose(t_); yr.append(math.atan2(R_[1, 0], R_[0, 0]))
    rate = math.degrees(wrap(math.degrees(yr[0] - yr[1])) * math.pi / 180) / 0.1
    allr.append((n, len(IE), len(ME), hit.sum(), off, spread, rate))
    print(f'f{n}: image vertical edges {len(IE)}, map edges {len(ME)}, matched {hit.sum()}; offset {off:+.2f} deg, spread (MAD) {spread:.2f}; diffs {np.round(diffs, 1).tolist()}', flush=True)
    if draw:
        vis = im.copy()
        for e in IE:
            cv2.line(vis, (int(e[5]), e[1]), (int(e[5]), e[2]), (0, 255, 0) if e[4] else (0, 255, 255), 2)
        for m in ME:
            dd = np.array([math.cos(math.radians(m[0])), math.sin(math.radians(m[0])), 0.0]) @ Rw
            u = int(CX - F * dd[1] / dd[0])
            P = np.array([[C[0] + m[1] * math.cos(math.radians(m[0])), C[1] + m[1] * math.sin(math.radians(m[0])), 0.0]])
            uv, f_ = project(C, Rw, P)
            cv2.line(vis, (u, 0), (u, 30), (255, 0, 255), 2)
            if f_[0]:
                cv2.circle(vis, (int(uv[0, 0]), int(uv[0, 1])), 5, (255, 0, 255), 2)
        cv2.putText(vis, f'f{n} off {off:+.1f} spread {spread:.1f}', (4, 630), 0, 0.45, (255, 255, 255), 1)
        cv2.imwrite(f'vert_s{ARGV[1]}_f{n}.jpg', vis)
A = np.array(allr, float); np.save(f'vert_s{ARGV[1]}{os.environ.get("TAG", "")}.npy', A)
g = A[:, 3] >= 2
print(f'ALL frames {len(A)}, with >=2 matches {g.sum()}; |offset| median {np.nanmedian(np.abs(A[g, 4])):.2f} p90 {np.nanpercentile(np.abs(A[g, 4]), 90):.2f}; '
      f'corr(offset, yaw rate) {np.corrcoef(A[g & ~np.isnan(A[:, 4]), 4], A[g & ~np.isnan(A[:, 4]), 6])[0, 1]:.2f} slope s {np.polyfit(A[g & ~np.isnan(A[:, 4]), 6], A[g & ~np.isnan(A[:, 4]), 4], 1)[0]:.3f}; '
      f'spread median {np.nanmedian(A[g, 5]):.2f}; match rate {A[:, 3].sum() / max(A[:, 2].sum(), 1) * 100:.0f}%')
