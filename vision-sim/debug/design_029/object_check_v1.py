"""Detector v0, object level only, on the frames the current tracker gets most wrong.

Uses only what the robot has, through sensors.Inputs (a whitelist that raises on any truth field):
frames t-1 and t, the gyro, the camera pose from the robot's kinematics and its servo encoder
readings, intrinsics. Truth is used only to draw the true outline for the reader and to score.

For an object hypothesis (a mask at t-1 and at t):
  1. its own motion: a homography fitted to the mask's pixels (ECC, starting from the mask shift);
  2. the background's motion: rotation from the camera, plus the floor plane;
  3. per pixel, log LR 'moves with the object' vs 'moves with the background', noise measured from the
     frames, plus resampling error from the local gradient;
  4. object level: inside the outline, pixels that the background explains better (it took in
     something that does not move with it); outside, near the outline, pixels that the object's
     motion explains better (it left out part of what moves with it). Summed evidence, in nats.

  python debug/design_029/object_check_v0.py world:frame [...]  -> debug/design_029/v0/*.png
"""

import math
import sys
from pathlib import Path

import cv2
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from frame_size import HEIGHT as IMG_H, WIDTH as IMG_W  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(ROOT / 'debug/design_027a4'))
from measure_effects import floor_warp  # noqa: E402
from sensors import Inputs  # noqa: E402

OUT = Path(__file__).parent / 'v1'
SEEDS = {'carpet_rolling': 300, 'pulsing_light_circle': 300, 'stop_and_go': 300, 'wood_fast': 300, 'wood_circle': 300,
         'tile_approach': 301, 'walker_on_wood': 300, 'plain_crossing': 300, 'tile_fast': 301, 'pulsing_light_wood': 300}


def rotvec(w):
    th = float(np.linalg.norm(w))
    if th < 1e-12:
        return np.eye(3)
    kx, ky, kz = w / th
    Kx = np.array([[0, -kz, ky], [kz, 0, -kx], [-ky, kx, 0]])
    return np.eye(3) + math.sin(th) * Kx + (1 - math.cos(th)) * Kx @ Kx


# The two images explain the camera's motion themselves (checked: from 'no motion' as the start and no
# sensor at all, coarse to fine recovers rotations up to 4 deg per frame to 0.03-0.05 deg). The
# kinematics are the starting point with a prior of their declared frame-to-frame error (sensors.py:
# jitter 0.1 deg, 0.2 mm per frame; the fixed mounting offset cancels between frames). Checked on 8
# frame pairs: relative rotation error 0.006-0.05 deg with the images, 0.08-0.26 deg without.
ROT_PRIOR = math.radians(0.1 * math.sqrt(2))  # per-frame kinematic jitter (sensors.py), two frames
POS_PRIOR = 0.0002 * math.sqrt(2)  # m
RIM_PX = [1]  # blend width each side of an outline (v2 measures it from the image)


def predict_background(d, k, P, R, prev=None, margin=1):
    """Previous frame carried to frame k: floor plane (z = 0) where a pixel's ray meets the floor,
    the rotation-only homography elsewhere."""
    prev = d['noisy'][k - 1].astype(np.float32) if prev is None else prev
    out, inside = floor_warp(prev, d['K'], d['cam_pos'][k - 1], d['cam_mat'][k - 1], P, R, 0.0)
    S = np.diag([1.0, -1.0, -1.0])
    H = d['K'] @ S @ R.T @ d['cam_mat'][k - 1] @ S @ np.linalg.inv(d['K'])
    rot = cv2.warpPerspective(prev, H, (IMG_W, IMG_H), borderValue=-1)
    pred = np.where(inside[..., None] if out.ndim == 3 else inside, out, rot)
    # only pixels whose source lies wholly inside what the previous frame saw (interpolation near the
    # border mixes in the fill value), and at least `margin` px from its edge (blur there is padding)
    seen = np.zeros((IMG_H, IMG_W), np.float32)
    seen[margin:IMG_H - margin, margin:IMG_W - margin] = 1
    fo, fi = floor_warp(seen, d['K'], d['cam_pos'][k - 1], d['cam_mat'][k - 1], P, R, 0.0)
    ro = cv2.warpPerspective(seen, H, (IMG_W, IMG_H), borderValue=0)
    cover = np.where(fi, fo, ro)
    bad = cover < 0.999
    if pred.ndim == 3:
        pred = np.where(bad[..., None], -1.0, pred)
    else:
        pred = np.where(bad, -1.0, pred)
    return pred


def fit_camera(d, k, exclude, sigma=3.0):
    """Camera pose at k explained by the two images themselves. Start from the kinematics (encoder
    readings) with a prior of their declared accuracy; adjust rotation and position so the background
    (everything outside the hypothesis' objects) lines up. Coarse to fine: at coarse scales (blur and
    sampling stride 32 down to 4 px) a motion of tens of pixels is within reach of the linearisation and only
    the rotation is fitted (position changes of a few mm move the picture by under a pixel there); at
    2 and 1 px all six. Gauss-Newton, numerical Jacobian, Huber weights."""
    cur0 = d['noisy'][k].astype(np.float32).mean(2)
    prev0 = d['noisy'][k - 1].astype(np.float32).mean(2)
    P0, R0 = d['cam_pos'][k], d['cam_mat'][k]
    keep = ~cv2.dilate(exclude.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
    prior_sd = np.array([ROT_PRIOR] * 3 + [POS_PRIOR] * 3)
    x = np.zeros(6)
    for level in (32, 16, 8, 4, 2, 1):
        cur = cv2.GaussianBlur(cur0, (0, 0), level / 2) if level > 1 else cur0
        prev = cv2.GaussianBlur(prev0, (0, 0), level / 2) if level > 1 else prev0
        use = keep.copy()
        stride = max(level, 2)
        sub = np.zeros_like(use)
        sub[::stride, ::stride] = True
        use &= sub
        free = np.arange(3) if level >= 4 else np.arange(6)
        noise = sigma / max(1.0, level / 2)  # blurring averages the noise down
        steps = np.array([1e-4 * level] * 3 + [1e-4 * level] * 3)
        def resid(x):
            pred = predict_background(d, k, P0 + x[3:], R0 @ rotvec(x[:3]), prev, margin=level + 1)
            return np.where(use & (pred >= 0), cur - pred, 0.0)[use]
        c = 1.345 * math.sqrt(2) * noise
        for _ in range(8):
            r = resid(x)
            J = np.zeros((r.size, 6))
            for i in free:
                e = np.zeros(6); e[i] = steps[i]
                J[:, i] = (resid(x + e) - r) / steps[i]
            wgt = np.where(np.abs(r) <= c, 1.0, c / np.maximum(np.abs(r), 1e-9))
            var = 2 * noise ** 2
            A = (J * wgt[:, None]).T @ J / var + np.diag(1 / prior_sd ** 2)
            g = (J * wgt[:, None]).T @ r / var + x / prior_sd ** 2  # gradient of the cost
            dx = np.zeros(6)
            dx[free] = -np.linalg.solve(A[np.ix_(free, free)], g[free])
            x = x + dx
            if np.all(np.abs(dx) < steps * 0.1):
                break
    return P0 + x[3:], R0 @ rotvec(x[:3]), x


def background_prediction(d, k, exclude=None):
    if exclude is None:
        return predict_background(d, k, d['cam_pos'][k], d['cam_mat'][k])
    P, R, _ = fit_camera(d, k, exclude)
    return predict_background(d, k, P, R)


def rotation_homography(d, k):
    S = np.diag([1.0, -1.0, -1.0])
    Rrel = S @ d['cam_mat'][k].T @ d['cam_mat'][k - 1] @ S
    return d['K'] @ Rrel @ np.linalg.inv(d['K'])


def object_motion(prev, cur, mask_prev, mask_cur, sigma):
    """The object's motion from t-1 to t, fitted on its own pixels. The simplest model that explains
    them: translation first; affine (shape change, rotation) only when its better fit pays for its four
    extra parameters (BIC: k/2 log n). An 8-parameter homography on a small, nearly uniform object is
    ill-posed (wood_circle 60 diverged)."""
    ys, xs = np.nonzero(mask_prev)
    yc, xc = np.nonzero(mask_cur)
    start = np.float32([[1, 0, xs.mean() - xc.mean()], [0, 1, ys.mean() - yc.mean()]])  # cur -> prev
    g0 = cv2.cvtColor(prev.astype(np.uint8), cv2.COLOR_RGB2GRAY).astype(np.float32)
    g1 = cv2.cvtColor(cur.astype(np.uint8), cv2.COLOR_RGB2GRAY).astype(np.float32)
    m8 = mask_cur.astype(np.uint8)
    n = int(mask_cur.sum()) * 3
    best = None
    for kind, k_par in ((cv2.MOTION_TRANSLATION, 2), (cv2.MOTION_AFFINE, 6)):
        W = start.copy() if best is None else best[1][:2].astype(np.float32).copy()
        try:
            _, W = cv2.findTransformECC(g1, g0, W, kind, (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 100, 1e-5), m8, 5)
        except cv2.error:
            continue
        Wi = np.vstack([W, [0, 0, 1]]).astype(np.float64)  # cur -> prev
        pred = cv2.warpAffine(prev.astype(np.float32), W, (IMG_W, IMG_H), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderValue=-1)
        e = ((cur - pred) ** 2)[mask_cur & (pred[..., 0] >= 0)]
        # neighbouring pixels are not independent: one sample per 3.9^2 px, for the fit and for the
        # number of samples in the BIC alike (counting every pixel favoured the affine 15-fold)
        n_eff = max(n / 3.9 ** 2, 2)
        cost = float(e.sum()) / (2 * 2 * sigma ** 2) / 3.9 ** 2 + 0.5 * k_par * math.log(n_eff)
        if best is None or cost < best[0]:
            best = (cost, Wi)
    if best is None:
        W = np.vstack([start, [0, 0, 1]]).astype(np.float64)
        return np.linalg.inv(W)
    return np.linalg.inv(best[1])  # prev -> cur


def shape_cost(piece):
    cs, _ = cv2.findContours(piece.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    return math.log(3) * sum(len(c) for c in cs)


def check(d, k, mask_prev, mask_cur):
    cur = d['noisy'][k].astype(np.float32)
    prev = d['noisy'][k - 1].astype(np.float32)
    P_fit, R_fit, _ = fit_camera(d, k, mask_prev | mask_cur)
    bg = predict_background(d, k, P_fit, R_fit)
    # noise: from the frame difference where the background prediction holds (median, robust)
    rb = cur - bg
    sigma = float(np.median(np.abs(rb[bg[..., 0] >= 0]))) / 0.6745 / math.sqrt(2) + 1e-3
    W = object_motion(prev, cur, mask_prev, mask_cur, sigma)
    ob = cv2.warpPerspective(prev, W, (IMG_W, IMG_H), borderValue=-1)
    valid = (bg[..., 0] >= 0) & (ob[..., 0] >= 0)
    grey = cur.mean(2)
    gy, gx = np.gradient(cv2.GaussianBlur(grey, (3, 3), 0))
    var = 2 * sigma ** 2 + (np.hypot(gx, gy) * 0.5) ** 2  # + resampling, half a pixel of motion error
    llr = ((rb ** 2).sum(2) - ((cur - ob) ** 2).sum(2)) / (2 * var[...])  # >0: moves with the object
    llr = np.where(valid, llr, 0.0)
    # only where the two motions predict different things can the pixel tell them apart
    llr = np.clip(llr, -50, 50)
    # Revealed: where the object was at t-1 (carried by the background motion) and is not now, the
    # background's prediction is the object's old pixels - wrong by construction. Those pixels are
    # explained as revealed surface, not as evidence either way.
    # (carried by the camera motion the images gave, widened by the edge blend: the blended pixels of
    # last frame's outline are in the old prediction too)
    shadowed = predict_background(d, k, P_fit, R_fit, prev=mask_prev.astype(np.float32)) > 0
    kr = np.ones((2 * RIM_PX[0] + 1, 2 * RIM_PX[0] + 1), np.uint8)
    was = cv2.dilate(shadowed.astype(np.uint8), kr).astype(bool) & ~mask_cur
    llr = np.where(was, 0.0, llr)
    # Edge pixels are blends of the object and what lies behind it (the image is formed at 2x and
    # averaged down: exactly one pixel of mixing on each side of an outline). A blend fits both
    # motions in part, so it is evidence for neither: one pixel each side of the outline, now and
    # where the object's motion carries last frame's outline.
    k3 = np.ones((2 * RIM_PX[0] + 1, 2 * RIM_PX[0] + 1), np.uint8)
    def rim(m):
        m = m.astype(np.uint8)
        return cv2.dilate(m, k3).astype(bool) & ~cv2.erode(m, k3).astype(bool)
    moved = cv2.warpPerspective(mask_prev.astype(np.float32), W, (IMG_W, IMG_H)) > 0.5
    llr = np.where(rim(mask_cur) | rim(moved), 0.0, llr)
    # Evidence is summed per image region (all its pixels, never only the ones leaning one way): in a
    # uniform area both motions predict the same colour and the sum stays near zero.
    size = int(math.sqrt(mask_cur.sum()))
    near = cv2.dilate(mask_cur.astype(np.uint8), np.ones((size + 1, size + 1), np.uint8)).astype(bool) & ~mask_cur
    lab = REGIONS(cur.astype(np.uint8), d, k)
    outside_with = np.zeros_like(mask_cur)
    inside_still = np.zeros_like(mask_cur)
    out_e = in_e = 0.0
    for r in np.unique(lab[near | mask_cur]):
        reg = lab == r
        o, i = reg & near, reg & mask_cur
        # A piece counts only if its evidence pays for describing it: to say 'this piece belongs
        # elsewhere' the piece's outline has to be stated, a chain code of ln 3 nats per boundary step
        # (three directions relative to the last). Below that the piece is noise, not a finding.
        if o.any():
            e = float(llr[o].sum())
            if e > shape_cost(o):
                outside_with |= o
                out_e += e
        if i.any():
            e = float(llr[i].sum())
            if -e > shape_cost(i):
                inside_still |= i
                in_e -= e
    return dict(llr=llr, W=W, sigma=sigma, out_e=out_e, out_px=int(outside_with.sum()),
                in_e=in_e, in_px=int(inside_still.sum()), outside_with=outside_with,
                inside_still=inside_still)


def background_prediction_mask(d, k, mask_prev):
    """Where a mask of frame k-1 lies in frame k under the background motion."""
    m = mask_prev.astype(np.float32)
    Hrot = rotation_homography(d, k)
    return cv2.warpPerspective(m, Hrot, (IMG_W, IMG_H)) > 0.5


def REGIONS(rgb, d, k):
    """Image regions from edges with thresholds from this frame's noise (028 scene layer)."""
    import scene_merge_toy as M
    prev_w = cv2.warpPerspective(d['noisy'][k - 1], np.eye(3), (IMG_W, IMG_H))
    return M.regions(rgb, M.edge_thresholds(rgb, prev_w))


def panel(d, k, mask, res, truth, title):
    img = cv2.cvtColor(d['noisy'][k], cv2.COLOR_RGB2BGR).copy()
    o = img.copy()
    o[res['outside_with']] = (255, 255, 0)  # cyan: moves with it but left out
    o[res['inside_still']] = (0, 128, 255)  # orange: inside but moves with the background
    img = cv2.addWeighted(o, 0.6, img, 0.4, 0)
    for m, col in ((truth, (255, 255, 255)), (mask, (255, 0, 255))):
        cs, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(img, cs, -1, col, 1)
    ys, xs = np.nonzero(truth | mask)
    r = int(max(np.ptp(ys), np.ptp(xs)) * 0.8) + 30
    cy, cx = int(ys.mean()), int(xs.mean())
    crop = img[max(0, cy - r):cy + r, max(0, cx - r):cx + r]
    crop = cv2.resize(crop, (360, 300), interpolation=cv2.INTER_NEAREST)
    head = np.zeros((70, 360, 3), np.uint8)
    cover = (mask & truth).sum() / max(1, truth.sum())
    extra = (mask & ~truth).sum() / max(1, mask.sum())
    if res['out_px'] == 0 and res['in_px'] == 0:
        verdict, vcol = 'DETECTOR: PASS - explained as one object', (80, 255, 80)
    else:
        parts = []
        if res['out_px']:
            parts.append(f'left out {res["out_px"]} px that move with it')
        if res['in_px']:
            parts.append(f'took in {res["in_px"]} px that stay with bg')
        verdict, vcol = 'DETECTOR: FAIL - ' + ', '.join(parts), (80, 80, 255)
    lines = [(title, (255, 255, 255)), (verdict, vcol),
             (f'  evidence: left out {res["out_e"]:.0f} nats, took in {res["in_e"]:.0f} nats', (200, 200, 200)),
             (f'truth (scoring only): cover {cover:.2f}  extra {extra:.2f}', (160, 160, 160))]
    for i, (s, col) in enumerate(lines):
        cv2.putText(head, s, (4, 15 + 16 * i), 0, 0.36, col, 1)
    return np.vstack([head, crop])


def main():
    OUT.mkdir(exist_ok=True)
    want = {}
    for a in sys.argv[1:]:
        w, k = a.split(':')
        want.setdefault(w, []).append(int(k))
    for world, ks in want.items():
        d = np.load(ROOT / f'data/seq029/{world}_s{SEEDS[world]}.npz')  # truth: evaluation and drawing only
        inp = Inputs(d, world)  # all the check may see
        tg = int(d['target_geom'])
        for k in ks:
            truth = [(d['seg_id'][j] == tg) & (d['seg_type'][j] == 5) for j in (k - 1, k)]
            rows = []
            for name, masks in (('tracker outline', [d['tracker_mask'][k - 1], d['tracker_mask'][k]]), ('true outline', truth)):
                if masks[0].sum() < 10 or masks[1].sum() < 10:
                    print(world, k, name, 'no outline in one of the two frames')
                    continue
                res = check(inp, k, masks[0], masks[1])
                print(f'{world} {k} {name:15s}: left-out {res["out_e"]:8.0f} nats {res["out_px"]:5d} px | inside-bg {res["in_e"]:8.0f} nats {res["in_px"]:5d} px | sigma {res["sigma"]:.2f}', flush=True)
                rows.append(panel(d, k, masks[1], res, truth[1], f'{world} f{k}: {name}'))
            if rows:
                img = np.hstack([np.pad(r, ((0, 0), (0, 6), (0, 0))) for r in rows])
                cv2.imwrite(str(OUT / f'{world}_f{k}.png'), img)


if __name__ == '__main__':
    main()
