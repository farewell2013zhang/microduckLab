"""footchk.py SEED [i...]: step G wall-foot lines, check vs the truth map (truth pose, user OK 2026-11-28).
Per frame: long straight edge segments below the horizon (HoughLinesP on con2 long edges, >= FLEN px), projected to
the floor with the camera pose -> world segments. Each is compared with the occupancy boundary: points sampled every
2 cm, distance to the nearest obstacle cell; a segment is ON A FOOT if its median distance < ONF m. For those: the
heading error vs the boundary direction (PCA of nearby boundary cells) and the median distance. Others = floor lines
(tiles, rugs, shadows) = distractors. Draws frames listed."""
import sys, os, math, numpy as np, cv2
MY = sys.argv[:]; sys.argv = [MY[0], MY[1]]
exec(open('/Users/samsung-pc/MicroduckLab/nav_work/nav/g7/con2.py').read().split('\nrows = []')[0])
FLEN = int(os.environ.get('FLEN', '40')); ONF = float(os.environ.get('ONF', '0.05')); MAXR = float(os.environ.get('MAXR', '3.0'))
bd = (occ & ~cv2.erode(occ.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool))
DT = cv2.distanceTransform((~occ).astype(np.uint8), cv2.DIST_L2, 5) * tres   # metres to the nearest obstacle cell
by, bx = np.where(bd)


def segs(im, C, Rw):
    E = edges(im).astype(np.uint8) * 255
    L = cv2.HoughLinesP(E, 1, np.pi / 360, 30, minLineLength=FLEN, maxLineGap=4)
    out = []
    if L is None:
        return out
    for x1, y1, x2, y2 in L[:, 0]:
        d = pix_dir(Rw, np.array([x1, x2], float), np.array([y1, y2], float))
        if (d[:, 2] > -0.03).any():
            continue
        P = C + d * (C[2] / -d[:, 2])[:, None]
        if np.hypot(*(P[:, :2] - C[:2]).T).max() > MAXR:
            continue
        out.append(((x1, y1, x2, y2), P[:, :2]))
    return out


def TOLR(P):
    r = float(np.hypot(*(P.mean(0) - CAMC[:2])))
    return 0.03 + 0.03 * r * r


CAMC = np.zeros(3)


def judge(P):
    n = max(int(np.linalg.norm(P[1] - P[0]) / 0.02), 2)
    pts = P[0] + (P[1] - P[0]) * np.linspace(0, 1, n)[:, None]
    ix = ((pts[:, 0] - tx0) / tres).astype(int); iy = ((pts[:, 1] - ty0) / tres).astype(int)
    ok = (ix >= 0) & (ix < occ.shape[1]) & (iy >= 0) & (iy < occ.shape[0])
    if ok.mean() < 0.8:
        return None
    dist = DT[iy[ok], ix[ok]]
    md = float(np.median(dist))
    if md >= TOLR(P):
        return md, None
    # boundary direction near the segment's middle
    mid = pts[len(pts) // 2]; mx, my = (mid[0] - tx0) / tres, (mid[1] - ty0) / tres
    sel = (np.abs(bx - mx) < 15) & (np.abs(by - my) < 15)
    if sel.sum() < 5:
        return md, None
    Q = np.stack([bx[sel], by[sel]], 1).astype(float); Q -= Q.mean(0)
    w, v = np.linalg.eigh(Q.T @ Q); dirb = v[:, 1]
    if w[1] < 3 * max(w[0], 1e-9):   # a corner, not a straight boundary
        return md, None
    ds = (P[1] - P[0]) / np.linalg.norm(P[1] - P[0])
    ang = math.degrees(math.acos(min(1.0, abs(ds @ dirb))))
    return md, ang


JB = int(os.environ.get('JB', '4'))


def strip_test(i, C, Rw, Li, seg):
    """floor-warp colour test on 3-px strips just above / below the segment into frame i-JB: (dE above, dE below)"""
    k = max(0, i - JB); Cj, Rj = pose(fr[k][1] - LAT, os.environ.get('POSE', 'truth'))
    if np.hypot(*(Cj[:2] - C[:2])) < 0.03:
        return None
    Lj = LJ.get(k)
    if Lj is None:
        Lj = lab(cv2.GaussianBlur(cv2.imread(f'{CAM}/{fr[k][0]:05d}.jpg'), (0, 0), 2)); LJ.clear(); LJ[k] = Lj
    x1, y1, x2, y2 = seg; t = np.linspace(0.1, 0.9, 25)
    xs, ys = x1 + (x2 - x1) * t, y1 + (y2 - y1) * t
    nx, ny = -(y2 - y1), (x2 - x1); nn = math.hypot(nx, ny); nx, ny = nx / nn, ny / nn
    if ny > 0:
        nx, ny = -nx, -ny   # normal pointing up in the image
    res = []
    for off in (4, 7, -4, -7):
        u, v = xs + nx * off, ys + ny * off
        ok = (u >= 0) & (u <= 359) & (v >= 0) & (v <= 639)
        d = pix_dir(Rw, u, v); dn = d[:, 2] < -0.02
        P = C + d * (C[2] / np.where(dn, -d[:, 2], 1))[:, None]
        uv, f_ = project(Cj, Rj, P)
        ok &= dn & f_ & (uv[:, 0] >= 0) & (uv[:, 0] <= 359) & (uv[:, 1] >= 0) & (uv[:, 1] <= 639)
        if ok.sum() < 8:
            return None
        a = Li[v[ok].astype(int), u[ok].astype(int)]; b = Lj[uv[ok, 1].astype(int), uv[ok, 0].astype(int)]
        res.append(float(np.median(np.linalg.norm(a - b, axis=1))))
    return max(res[0], res[1]), max(res[2], res[3])


TW = float(os.environ.get('TW', '0.6')); HF_ = float(os.environ.get('HFR', '0.5')); NB = int(os.environ.get('NB', '3')); DH = float(os.environ.get('DH', '0.06'))


def tof_pts(w, key):
    """ToF obstacle hits (zh) and floor points (zf) of log rows within +-TW s, in the world (each row's own pose)"""
    k0, k1 = np.searchsorted(wall, w - TW), np.searchsorted(wall, w + TW)
    H, Fl = [], []
    for r in R[k0:k1]:
        z = r.get('tofz')
        if not z:
            continue
        x, y, th = r[key][:3]; c, s_ = math.cos(th), math.sin(th)
        for src, dst in ((z.get('zh', []), H), (z.get('zf', []), Fl)):
            for a, b in src:
                dst.append((x + c * a - s_ * b, y + s_ * a + c * b))
    return np.array(H).reshape(-1, 2), np.array(Fl).reshape(-1, 2)


def tof_judge(P, C, H, Fl):
    """'foot' if >= half the segment lies within DH of an obstacle hit; 'floor' if >= 3 floor points lie just beyond
    the line (0.05-0.6 m further from the camera, within its bearing span); else None (untestable)"""
    n = max(int(np.linalg.norm(P[1] - P[0]) / 0.03), 2)
    pts = P[0] + (P[1] - P[0]) * np.linspace(0, 1, n)[:, None]
    hit_near = False
    if len(H):
        dh = np.hypot(*(pts[:, None] - H[None]).transpose(2, 0, 1)).min(1)
        hit_near = np.mean(dh < max(DH, TOLR(P))) >= HF_
    if len(Fl):
        a0, a1 = [math.atan2(*(q - C[:2])[::-1]) for q in P]
        af = np.arctan2(Fl[:, 1] - C[1], Fl[:, 0] - C[0])
        lo, hi = min(a0, a1), max(a0, a1)
        if hi - lo < math.pi:
            inside = (af > lo) & (af < hi)
            # range of the line along each floor point's bearing
            d = (P[1] - P[0]); nrm = np.array([-d[1], d[0]]); nrm /= np.linalg.norm(nrm)
            rf = np.hypot(Fl[:, 0] - C[0], Fl[:, 1] - C[1])
            ub = np.stack([np.cos(af), np.sin(af)], 1)
            den = ub @ nrm; t_line = ((P[0] - C[:2]) @ nrm) / np.where(np.abs(den) < 1e-6, 1e-6, den)
            beyond = inside & (rf > t_line + 0.05) & (rf < t_line + 0.6)
            if beyond.sum() >= NB:
                return 'floor'
    return 'foot' if hit_near else None


LJ = {}
draw = [int(x) for x in MY[2:]]
sel = draw if draw else list(range(20, len(fr), int(os.environ.get('STEP', '50'))))
A = []; per = []
for i in sel:
    n, w = fr[i]; C, Rw = pose(w - LAT, os.environ.get('POSE', 'truth')); CAMC[:] = C
    im = cv2.imread(f'{CAM}/{n:05d}.jpg'); S = segs(im, C, Rw); nf = nd = 0
    Li = lab(cv2.GaussianBlur(im, (0, 0), 2))
    TH, TF = tof_pts(w - LAT, os.environ.get('POSE', 'truth'))
    vis = im.copy() if draw else None
    for (x1, y1, x2, y2), P in S:
        j = judge(P)
        if j is None:
            continue
        rng = float(np.hypot(*(P.mean(0) - C[:2])))
        st_ = strip_test(i, C, Rw, Li, (x1, y1, x2, y2))
        tj = tof_judge(P, C, TH, TF)
        A.append((n, j[0] / TOLR(P) * ONF, j[1] if j[1] is not None else np.nan, rng, np.linalg.norm(P[1] - P[0]), *(st_ if st_ else (np.nan, np.nan)),
                  {'foot': 1, 'floor': 0, None: -1}[tj]))
        foot = j[0] < TOLR(P); nf += foot; nd += not foot
        if draw:
            col = {(1, 1): (0, 255, 0), (0, 1): (255, 0, 255), (1, 0): (0, 255, 255)}.get((int(foot), int(tj == 'foot')), (0, 0, 160))
            cv2.line(vis, (x1, y1), (x2, y2), col, 2 if col != (0, 0, 160) else 1)
    per.append((n, nf, nd))
    if draw:
        cv2.putText(vis, f'f{n}: green map+ToF foot, magenta ToF only, yellow map only', (4, 630), 0, 0.4, (255, 255, 255), 1)
        cv2.imwrite(f'footchk_s{MY[1]}_f{n}.jpg', vis)
A = np.array(A); per = np.array(per)
foot = A[:, 1] < ONF; ang = A[foot, 2]
print(f'frames {len(per)}: segments {len(A)}, on a foot {foot.mean() * 100:.0f}% (per frame median {np.median(per[:, 1]):.0f} foot, {np.median(per[:, 2]):.0f} other; frames with >= 1 foot {np.mean(per[:, 1] >= 1) * 100:.0f}%)')
print(f'foot segments: distance median {np.median(A[foot, 1]) * 100:.1f} cm; heading error vs boundary median {np.nanmedian(ang):.2f} p90 {np.nanpercentile(ang, 90):.2f} deg (n {np.isfinite(ang).sum()}); range median {np.median(A[foot, 3]):.2f} m')
up, lo_ = A[:, 5], A[:, 6]; g = np.isfinite(up)
print(f'strip test (dE above / below, into frame i-{JB}): tested {g.mean() * 100:.0f}%')
for nm, m in (('foot', foot & g), ('other', ~foot & g)):
    print(f'  {nm}: n {m.sum()}, above pct 25/50/75 {np.percentile(up[m], [25, 50, 75]).round(1)}, below {np.percentile(lo_[m], [25, 50, 75]).round(1)}')
for th in (6, 10, 15):
    cls = g & (up > th) & (lo_ < th)
    print(f'  rule above > {th} and below < {th}: foot recall {np.mean(cls[foot & g]) * 100:.0f}%, other passing {np.mean(cls[~foot & g]) * 100:.1f}% -> precision {np.sum(cls & foot) / max(cls.sum(), 1) * 100:.0f}% ({cls.sum()} passed)')
tj = A[:, 7]
print(f'ToF judge (hits within {DH} m / floor beyond): foot-labelled {np.mean(tj == 1) * 100:.0f}%, floor-labelled {np.mean(tj == 0) * 100:.0f}%, untestable {np.mean(tj == -1) * 100:.0f}%')
print(f'  ToF foot: precision vs map {np.mean(foot[tj == 1]) * 100:.0f}% ({(tj == 1).sum()}), recall {np.mean(tj[foot] == 1) * 100:.0f}%; ToF floor: map-foot among them {np.mean(foot[tj == 0]) * 100:.1f}%')
for lo, hi in ((0, 1), (1, 2), (2, 3)):
    s_ = (A[:, 3] >= lo) & (A[:, 3] < hi)
    print(f'  range {lo}-{hi} m: segments {s_.sum()}, on a foot {np.mean(foot[s_]) * 100:.0f}%, foot distance median {np.median(A[s_ & foot, 1]) * 100:.1f} cm, heading err median {np.nanmedian(A[s_ & foot, 2]):.2f}')
