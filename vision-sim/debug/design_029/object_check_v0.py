"""Detector v0, object level only, on the frames the current tracker gets most wrong.

Uses only what the robot has: frames t-1 and t, the camera motion from head kinematics (here the
recorded camera pose; the robot's joint readings carry noise, to be added), intrinsics. Truth is used
only to draw the true outline for the reader and to score, never inside the check.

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

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(ROOT / 'debug/design_027a4'))
from measure_effects import floor_warp  # noqa: E402

OUT = Path(__file__).parent / 'v0'
SEEDS = {'carpet_rolling': 300, 'pulsing_light_circle': 300, 'stop_and_go': 300, 'wood_fast': 300, 'wood_circle': 300,
         'tile_approach': 301, 'walker_on_wood': 300, 'plain_crossing': 300, 'tile_fast': 301, 'pulsing_light_wood': 300}


def background_prediction(d, k):
    """Previous frame carried to frame k as if everything were floor (plane z = 0) seen by the moving
    camera. Static objects off the floor get only the rotation right; with the small translations
    measured (0-2.5 mm/frame) their parallax is under 1 px at their distances."""
    prev = d['noisy'][k - 1].astype(np.float32)
    out, inside = floor_warp(prev, d['K'], d['cam_pos'][k - 1], d['cam_mat'][k - 1], d['cam_pos'][k], d['cam_mat'][k], 0.0)
    # above the horizon there is no floor point: use the rotation-only homography there
    S = np.diag([1.0, -1.0, -1.0])
    Rrel = S @ d['cam_mat'][k].T @ d['cam_mat'][k - 1] @ S
    Hrot = d['K'] @ Rrel @ np.linalg.inv(d['K'])
    rot = cv2.warpPerspective(prev, Hrot, (640, 360), borderValue=-1)
    out = np.where(inside[..., None], out, rot)
    return out


def object_motion(prev, cur, mask_prev, mask_cur):
    """Homography of the object from t-1 to t, fitted on the object's own pixels."""
    ys, xs = np.nonzero(mask_prev)
    yc, xc = np.nonzero(mask_cur)
    W = np.eye(3, dtype=np.float32)
    W[0, 2], W[1, 2] = xc.mean() - xs.mean(), yc.mean() - ys.mean()
    g0 = cv2.cvtColor(prev.astype(np.uint8), cv2.COLOR_RGB2GRAY).astype(np.float32)
    g1 = cv2.cvtColor(cur.astype(np.uint8), cv2.COLOR_RGB2GRAY).astype(np.float32)
    try:
        # warp maps template (cur) coords to input (prev) coords: fit on the current outline
        Winv = np.linalg.inv(W).astype(np.float32)
        _, Winv = cv2.findTransformECC(g1, g0, Winv, cv2.MOTION_HOMOGRAPHY,
                                       (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 100, 1e-5),
                                       mask_cur.astype(np.uint8), 5)
        return np.linalg.inv(Winv)
    except cv2.error:
        return W


def check(d, k, mask_prev, mask_cur):
    cur = d['noisy'][k].astype(np.float32)
    prev = d['noisy'][k - 1].astype(np.float32)
    bg = background_prediction(d, k)
    W = object_motion(prev, cur, mask_prev, mask_cur)
    ob = cv2.warpPerspective(prev, W, (640, 360), borderValue=-1)
    valid = (bg[..., 0] >= 0) & (ob[..., 0] >= 0)
    # noise: from the frame difference where the background prediction holds (median, robust)
    rb = cur - bg
    sigma = float(np.median(np.abs(rb[valid]))) / 0.6745 / math.sqrt(2) + 1e-3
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
    was = background_prediction_mask(d, k, mask_prev) & ~mask_cur
    llr = np.where(was, 0.0, llr)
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
        if o.any():
            e = float(llr[o].sum())
            if e > 0:
                outside_with |= o
                out_e += e
        if i.any():
            e = float(llr[i].sum())
            if e < 0:
                inside_still |= i
                in_e -= e
    return dict(llr=llr, W=W, sigma=sigma, out_e=out_e, out_px=int(outside_with.sum()),
                in_e=in_e, in_px=int(inside_still.sum()), outside_with=outside_with,
                inside_still=inside_still)


def background_prediction_mask(d, k, mask_prev):
    """Where a mask of frame k-1 lies in frame k under the background motion."""
    m = mask_prev.astype(np.float32)
    S = np.diag([1.0, -1.0, -1.0])
    Rrel = S @ d['cam_mat'][k].T @ d['cam_mat'][k - 1] @ S
    Hrot = d['K'] @ Rrel @ np.linalg.inv(d['K'])
    return cv2.warpPerspective(m, Hrot, (640, 360)) > 0.5


def REGIONS(rgb, d, k):
    """Image regions from edges with thresholds from this frame's noise (028 scene layer)."""
    import scene_merge_toy as M
    prev_w = cv2.warpPerspective(d['noisy'][k - 1], np.eye(3), (640, 360))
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
    crop = cv2.resize(crop, (300, 300), interpolation=cv2.INTER_NEAREST)
    head = np.zeros((70, 300, 3), np.uint8)
    cover = (mask & truth).sum() / max(1, truth.sum())
    extra = (mask & ~truth).sum() / max(1, mask.sum())
    lines = [title, f'cover {cover:.2f}  extra {extra:.2f}',
             f'left out, moves with it: {res["out_e"]:.0f} nats ({res["out_px"]} px)',
             f'inside, moves with bg:   {res["in_e"]:.0f} nats ({res["in_px"]} px)']
    for i, s in enumerate(lines):
        cv2.putText(head, s, (4, 15 + 16 * i), 0, 0.4, (255, 255, 255), 1)
    return np.vstack([head, crop])


def main():
    OUT.mkdir(exist_ok=True)
    want = {}
    for a in sys.argv[1:]:
        w, k = a.split(':')
        want.setdefault(w, []).append(int(k))
    for world, ks in want.items():
        d = np.load(ROOT / f'data/seq029/{world}_s{SEEDS[world]}.npz')
        tg = int(d['target_geom'])
        for k in ks:
            truth = [(d['seg_id'][j] == tg) & (d['seg_type'][j] == 5) for j in (k - 1, k)]
            rows = []
            for name, masks in (('tracker outline', [d['tracker_mask'][k - 1], d['tracker_mask'][k]]), ('true outline', truth)):
                if masks[0].sum() < 10 or masks[1].sum() < 10:
                    print(world, k, name, 'no outline in one of the two frames')
                    continue
                res = check(d, k, masks[0], masks[1])
                print(f'{world} {k} {name:15s}: left-out {res["out_e"]:8.0f} nats {res["out_px"]:5d} px | inside-bg {res["in_e"]:8.0f} nats {res["in_px"]:5d} px | sigma {res["sigma"]:.2f}', flush=True)
                rows.append(panel(d, k, masks[1], res, truth[1], f'{world} f{k}: {name}'))
            if rows:
                img = np.hstack([np.pad(r, ((0, 0), (0, 6), (0, 0))) for r in rows])
                cv2.imwrite(str(OUT / f'{world}_f{k}.png'), img)


if __name__ == '__main__':
    main()
