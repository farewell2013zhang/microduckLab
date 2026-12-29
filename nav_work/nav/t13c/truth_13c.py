# t13b/truth_13b.py: copy of t11/truth_11.py for t13b/runs with per-run mover size / colour band (configure).
# t8/truth_8.py: copy of t7/truth.py (T7v truth keys) reading/writing t8/runs.
"""t7/truth.py TAG: design 055 T7 - per-frame truth of the mover (the 0.45 x 0.20 x 0.25 m orange box) in the head camera.
Camera pose: true trunk (x, y, yaw from the simulator, exact where a body read has the frame's sim time, else interpolated)
+ the robotd head attitude at the frame's render stamp (head lag from TAG.sync.json; robotd matches the true joint to
0.1-0.3 deg). Mover: follow.mover_w (truth), its heading = direction of motion. Box corners projected -> polygon;
visible pixels = the box's colour (HSV) inside the polygon dilated 20 px. Out runs/TAG.truth.npz:
sim_t, inview (polygon centre within the image, in front), npx visible box pixels, cu/cv centroid of visible pixels,
pu/pv projected box centre, poly bbox, dist, speed, still_s (time the mover has been still, < 0.05 m/s), and the
true world bearing pieces (camera position / yaw) for bearing errors."""
import sys, json, numpy as np, cv2
sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/t7')
sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/g7')
from load import load, robotd_at, RUNS
RUNS = '/Users/samsung-pc/MicroduckLab/nav_work/nav/t13c/runs'  # t8 copy
from cam import cam_pose, project

LX, LY, LZ = 0.45, 0.20, 0.25
HSV_LO, HSV_HI = np.array([5, 180, 40]), np.array([16, 255, 255])


def box_mask(bgr):
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    if HSV_LO[0] < 0:   # T13b: red wraps round hue 0
        lo2 = HSV_LO.copy(); lo2[0] += 180; hi2 = HSV_HI.copy(); hi2[0] = 179; lo1 = HSV_LO.copy(); lo1[0] = 0
        return (cv2.inRange(hsv, lo1, HSV_HI) > 0) | (cv2.inRange(hsv, lo2, hi2) > 0)
    return cv2.inRange(hsv, HSV_LO, HSV_HI) > 0


def configure(tag):
    """T13b: box size and colour band from the run's mover file (t13b/mover_l_sSEED.json)."""
    global LX, LY, LZ, HSV_LO, HSV_HI
    import re
    m = json.load(open('/Users/samsung-pc/MicroduckLab/nav_work/nav/%s/mover_l_s%s.json' % (tag[:4], re.search(r'_s(\d+)$', tag).group(1))))
    LX, LY, LZ = m['size']; HSV_LO, HSV_HI = np.array(m['hsv_lo']), np.array(m['hsv_hi'])


# ---- T7v (2026-12-06): truth from the box's own projected outline, registered to the picture.
# Before T7v the truth was box colour inside the projected axis-aligned bbox + 20 px. The projection is off by a few to
# ~40 px (median ~7 px too high), so (a) the box was cut at the bbox edge (mostly its bottom: ~17 % of moving frames had the
# truth ending exactly on the gate line) and (b) any same-coloured furniture / floor inside the bbox counted as box.
# Now: the projected convex outline (8 corners) is shifted by the (dx, dy) within +-SHIFT px that best explains the box colour
# (colour inside the outline minus colour in a RING px band around it, small prior towards no shift); truth = box colour
# inside the shifted outline + EDGE px. amb = box colour 4-connected to the truth continues > AMB_FRAC of the truth into
# the 3..15 px band around the outline: a same-coloured object touches / covers the box, which colour cannot separate
# (no depth in the recordings) -> such frames are 'cannot tell' and are left out of scoring.
SHIFT, RING, EDGE, AMB_FRAC = 40, 6, 3, 0.15


def _outline(shape, uv, dx=0, dy=0, pad=0):
    H = np.zeros((shape[0] + 2 * pad, shape[1] + 2 * pad), np.uint8)
    pts = np.clip(np.round(uv + [dx + pad, dy + pad]), -1e5, 1e5).astype(np.int32)
    cv2.fillConvexPoly(H, cv2.convexHull(pts), 1); return H


def aligned_truth(bgr, uv, hm=None):
    """uv: the 8 projected box corners (column, row). Returns truth mask, dx, dy, amb."""
    hm = box_mask(bgr) if hm is None else hm
    h, w = hm.shape; P = SHIFT + RING + 2
    H = _outline(hm.shape, uv, pad=P)                                     # outline at zero shift on the padded canvas
    ys, xs = np.nonzero(H)
    if len(ys) == 0: return np.zeros_like(hm), 0, 0, False
    Hd = cv2.dilate(H, np.ones((2 * RING + 1, 2 * RING + 1), np.uint8))
    y0, y1, x0, x1 = max(ys.min() - RING, 0), min(ys.max() + RING + 1, h + 2 * P), max(xs.min() - RING, 0), min(xs.max() + RING + 1, w + 2 * P)
    kern = (H[y0:y1, x0:x1].astype(np.float32) - (Hd[y0:y1, x0:x1] - H[y0:y1, x0:x1]).astype(np.float32))
    img = np.zeros((h + 4 * P, w + 4 * P), np.float32); img[2 * P:2 * P + h, 2 * P:2 * P + w] = hm   # canvas pad P + P more for shifts
    win = img[y0 + P - SHIFT:y1 + P + SHIFT, x0 + P - SHIFT:x1 + P + SHIFT]
    sc = cv2.matchTemplate(win, kern, cv2.TM_CCORR)                       # (2 SHIFT + 1)^2, index (dy + SHIFT, dx + SHIFT)
    g = np.arange(-SHIFT, SHIFT + 1, dtype=np.float32)
    sc = sc - 0.02 * H.sum() * ((g[:, None] ** 2 + g[None, :] ** 2) / SHIFT ** 2)   # tie-break towards the projection
    dy, dx = np.unravel_index(int(np.argmax(sc)), sc.shape); dy -= SHIFT; dx -= SHIFT
    Hs = _outline(hm.shape, uv, dx, dy) > 0
    tm = hm & cv2.dilate(Hs.astype(np.uint8), np.ones((2 * EDGE + 1, 2 * EDGE + 1), np.uint8)).astype(bool)
    amb = False
    if tm.sum():
        n, lab = cv2.connectedComponents(hm.astype(np.uint8), connectivity=4)
        keep = np.unique(lab[tm]); keep = keep[keep > 0]
        band = cv2.dilate(Hs.astype(np.uint8), np.ones((31, 31), np.uint8)).astype(bool) & ~cv2.dilate(Hs.astype(np.uint8), np.ones((2 * EDGE + 1, 2 * EDGE + 1), np.uint8)).astype(bool)
        amb = bool((np.isin(lab, keep) & band).sum() > AMB_FRAC * tm.sum())
    return tm, int(dx), int(dy), amb


def truth_v(bgr, Z, i):
    """T7v truth of frame i from a TAG.truth.npz with the T7v keys: (mask, amb); mask is empty if the box is not projected."""
    if not np.isfinite(Z['uv'][i]).all(): return np.zeros(bgr.shape[:2], bool), False
    Hs = _outline(bgr.shape[:2], Z['uv'][i], int(Z['sx'][i]), int(Z['sy'][i])).astype(np.uint8)
    return box_mask(bgr) & cv2.dilate(Hs, np.ones((2 * EDGE + 1, 2 * EDGE + 1), np.uint8)).astype(bool), bool(Z['amb'][i])


def main(tag, draw=None):
    configure(tag)
    D = load(tag, RUNS); R, T, F = D['R'], D['T'], D['F']
    sy = json.load(open(f'{RUNS}/{tag}.sync.json'))
    S = robotd_at(R, F['stamp_mono'] + sy['head_lag_ms'] * 1e6)
    st = T['st']; tr = T['trunk']; ty = T['yaw']
    k = np.clip(np.searchsorted(st, F['sim_t']), 0, len(st) - 1)
    ex = np.abs(st[k] - F['sim_t']) < 1e-3
    tx = np.where(ex, tr[k, 0], np.interp(F['sim_t'], st, tr[:, 0]))
    tyy = np.where(ex, tr[k, 1], np.interp(F['sim_t'], st, tr[:, 1]))
    tw = np.where(ex, ty[k], np.interp(F['sim_t'], st, ty))
    # mover truth along rows (sim_t0 of the row; the movables read is next to it)
    rows = [r for r in D['rows'] if (r.get('follow') or {}).get('mover_w') is not None]
    ms = np.array([r['sim_t0'] for r in rows]); mp = np.array([r['follow']['mover_w'] for r in rows])
    o = np.argsort(ms); ms, mp = ms[o], mp[o]
    mx, my = np.interp(F['sim_t'], ms, mp[:, 0]), np.interp(F['sim_t'], ms, mp[:, 1])
    # speed over 0.2 s, heading = last direction of motion, still time
    t = F['sim_t']
    pa = np.stack([np.interp(t - 0.2, ms, mp[:, 0]), np.interp(t - 0.2, ms, mp[:, 1])], 1)
    sp = np.hypot(mx - pa[:, 0], my - pa[:, 1]) / 0.2
    hdg = np.zeros(len(t)); still = np.zeros(len(t)); h = 0.0
    for i in range(len(t)):
        if sp[i] > 0.05: h = np.arctan2(my[i] - pa[i, 1], mx[i] - pa[i, 0])
        hdg[i] = h
        still[i] = 0.0 if sp[i] >= 0.05 else (still[i - 1] + (t[i] - t[i - 1]) if i else 0.0)
    out = {k_: np.zeros(len(t)) for k_ in ('inview', 'npx', 'cu', 'cv', 'pu', 'pv', 'x0', 'y0', 'x1', 'y1', 'dist', 'cx', 'cy', 'cyaw', 'front',
                                           'sx', 'sy', 'amb', 'npx_v', 'cu_v', 'cv_v')}   # T7v keys: shift, cannot-tell, new visible px
    out['uv'] = np.full((len(t), 8, 2), np.nan)
    cxs = np.array([[sx * LX / 2, sy_ * LY / 2] for sx in (-1, 1) for sy_ in (-1, 1)])
    for i in range(len(t)):
        hd = {'now_quat': S['tq'][i], 'now_grav': S['grav'][i], 'now_h': float(S['th'][i]), 'tof_pos': S['tpos'][i]}
        C, Rwc = cam_pose(hd, tx[i], tyy[i], tw[i], now=True)
        c, s = np.cos(hdg[i]), np.sin(hdg[i])
        P = [[mx[i] + c * a - s * b, my[i] + s * a + c * b, z] for a, b in cxs for z in (0.0, LZ)]
        uv, fr = project(C, Rwc, np.array(P))
        cen, cf = project(C, Rwc, np.array([[mx[i], my[i], LZ / 2]]))
        out['pu'][i], out['pv'][i] = cen[0]
        out['front'][i] = cf[0]
        out['dist'][i] = np.hypot(mx[i] - C[0], my[i] - C[1])
        out['cx'][i], out['cy'][i] = C[0], C[1]
        out['cyaw'][i] = np.arctan2(Rwc[1, 0], Rwc[0, 0])
        out['x0'][i] = out['y0'][i] = out['x1'][i] = out['y1'][i] = np.nan
        if not fr.all():
            continue
        x0, y0 = uv.min(0); x1, y1 = uv.max(0)
        out['x0'][i], out['y0'][i], out['x1'][i], out['y1'][i] = x0, y0, x1, y1
        if x1 < 0 or x0 > 359 or y1 < 0 or y0 > 639:
            continue
        out['inview'][i] = 1; out['uv'][i] = uv
        bgr = cv2.imread(F['path'][i])
        hull = cv2.convexHull(uv.astype(np.float32)).astype(np.int32)
        pm = np.zeros(bgr.shape[:2], np.uint8); cv2.fillConvexPoly(pm, hull, 1)
        pm = cv2.dilate(pm, np.ones((41, 41), np.uint8)) > 0   # the projection is off by up to ~35 px at 0.4 m
        m = box_mask(bgr) & pm
        out['npx'][i] = m.sum()
        if m.sum():
            ys, xs = np.nonzero(m); out['cu'][i], out['cv'][i] = xs.mean(), ys.mean()
        tv, out['sx'][i], out['sy'][i], out['amb'][i] = aligned_truth(bgr, uv)   # T7v
        out['npx_v'][i] = tv.sum()
        if tv.sum():
            ys, xs = np.nonzero(tv); out['cu_v'][i], out['cv_v'][i] = xs.mean(), ys.mean()
        if draw is not None and i in draw:
            v = bgr.copy(); cv2.polylines(v, [hull], True, (0, 255, 0), 1); v[m] = (255, 0, 255)
            cv2.imwrite(f'{RUNS}/../dbg_truth_{tag}_{i}.png', np.hstack([bgr, v]))
    np.savez(f'{RUNS}/{tag}.truth.npz', sim_t=t, speed=sp, still_s=still, mx=mx, my=my, **out)
    print(tag, 'frames', len(t), 'in view', int(out['inview'].sum()), 'visible (>=40 px)', int((out['npx'] >= 40).sum()))


if __name__ == '__main__':
    main(sys.argv[1], set(int(x) for x in sys.argv[2].split(',')) if len(sys.argv) > 2 else None)
