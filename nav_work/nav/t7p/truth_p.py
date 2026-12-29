# t7p copy of t7o/truth_o.py (t7p/runs)
# t7o/truth_o.py: copy of t7/truth.py reading t7o/runs.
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
RUNS = '/Users/samsung-pc/MicroduckLab/nav_work/nav/t7p/runs'  # t7o copy
from cam import cam_pose, project

LX, LY, LZ = 0.45, 0.20, 0.25
HSV_LO, HSV_HI = np.array([5, 180, 40]), np.array([16, 255, 255])


def box_mask(bgr):
    return cv2.inRange(cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV), HSV_LO, HSV_HI) > 0


def main(tag, draw=None):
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
    out = {k_: np.zeros(len(t)) for k_ in ('inview', 'npx', 'cu', 'cv', 'pu', 'pv', 'x0', 'y0', 'x1', 'y1', 'dist', 'cx', 'cy', 'cyaw', 'front')}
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
        out['inview'][i] = 1
        bgr = cv2.imread(F['path'][i])
        hull = cv2.convexHull(uv.astype(np.float32)).astype(np.int32)
        pm = np.zeros(bgr.shape[:2], np.uint8); cv2.fillConvexPoly(pm, hull, 1)
        pm = cv2.dilate(pm, np.ones((41, 41), np.uint8)) > 0   # the projection is off by up to ~35 px at 0.4 m
        m = box_mask(bgr) & pm
        out['npx'][i] = m.sum()
        if m.sum():
            ys, xs = np.nonzero(m); out['cu'][i], out['cv'][i] = xs.mean(), ys.mean()
        if draw is not None and i in draw:
            v = bgr.copy(); cv2.polylines(v, [hull], True, (0, 255, 0), 1); v[m] = (255, 0, 255)
            cv2.imwrite(f'{RUNS}/../dbg_truth_{tag}_{i}.png', np.hstack([bgr, v]))
    np.savez(f'{RUNS}/{tag}.truth.npz', sim_t=t, speed=sp, still_s=still, mx=mx, my=my, **out)
    print(tag, 'frames', len(t), 'in view', int(out['inview'].sum()), 'visible (>=40 px)', int((out['npx'] >= 40).sum()))


if __name__ == '__main__':
    main(sys.argv[1], set(int(x) for x in sys.argv[2].split(',')) if len(sys.argv) > 2 else None)
