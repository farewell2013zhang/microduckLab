"""Does relative depth find what SAM 2 left out of the object (the darker face of a box), without
flagging background? Evaluation of the criterion only (truth scores it, the criterion uses only the
image-derived depth and SAM 2's mask).

Criterion, per frame, for SAM 2's mask M and the network's relative inverse depth D (fed upright):
  surface   a plane (a + b x + c y) fitted to D on M's inner ring (pixels 3..10 px inside the outline):
            the object's surface near its outline, extrapolated outwards
  roughness the robust spread of D about that plane on the ring (the object's own depth variation +
            the network's noise)
  candidate pixels outside M within REACH px whose D matches the extrapolated surface to within the
            roughness (Gaussian) better than it matches the background just beyond (the median D of
            the outer ring REACH..REACH+8 px, same spread) - both models' likelihoods, prior 1/2;
            kept if connected to M
REACH = 12 px: the depth network's boundary blur (2-9 px measured) plus a margin; declared.

  python debug/design_032/depth_complete_check.py   -> per world: missed px found / false px added
"""

import sys
from pathlib import Path

import cv2
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from frame_size import HEIGHT as IMG_H, WIDTH as IMG_W  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'debug/design_029'))
sys.path.insert(0, str(ROOT / 'debug/design_027a4'))
import object_check_v1 as V1  # noqa: E402
from sensors import Inputs  # noqa: E402

REACH = 12
SEG = '--seg' in sys.argv
FLOOR = '--floor' in sys.argv


def candidates(D, M):
    m8 = M.astype(np.uint8)
    din = cv2.distanceTransform(m8, cv2.DIST_L2, 3)
    dout = cv2.distanceTransform(1 - m8, cv2.DIST_L2, 3)
    ring = M & (din >= 3) & (din <= 10)
    if ring.sum() < 20:
        return np.zeros_like(M)
    ys, xs = np.nonzero(ring)
    X = np.stack([np.ones(len(xs)), xs, ys], 1).astype(np.float64)
    c = np.linalg.lstsq(X, D[ys, xs], rcond=None)[0]
    for _ in range(3):  # robust refit
        r = D[ys, xs] - X @ c
        w = 1 / np.maximum(np.abs(r), np.median(np.abs(r)) + 1e-6)
        c = np.linalg.lstsq(X * w[:, None], D[ys, xs] * w, rcond=None)[0]
    s = 1.4826 * float(np.median(np.abs(D[ys, xs] - X @ c))) + 1e-6
    near = ~M & (dout <= REACH)
    outer = ~M & (dout > REACH) & (dout <= REACH + 8)
    if outer.sum() < 20:
        return np.zeros_like(M)
    bg = float(np.median(D[outer]))
    s_bg = max(1.4826 * float(np.median(np.abs(D[outer] - bg))), s)
    yy, xx = np.nonzero(near)
    pred = c[0] + c[1] * xx + c[2] * yy
    l_obj = -0.5 * ((D[yy, xx] - pred) / s) ** 2 - np.log(s)
    l_bg = -0.5 * ((D[yy, xx] - bg) / s_bg) ** 2 - np.log(s_bg)
    cand = np.zeros_like(M)
    cand[yy[l_obj > l_bg], xx[l_obj > l_bg]] = True
    # connected to M
    k, lab = cv2.connectedComponents((cand | M).astype(np.uint8), connectivity=8)
    keep = np.unique(lab[M])
    return cand & np.isin(lab, keep[keep > 0])


def depth_segments(D):
    """Regions of continuous depth: Canny on the depth map, thresholds from the depth map's own noise
    (robust spread of its Laplacian, through the same blur and Sobel as Canny, low = what noise exceeds
    at alpha 1e-3, high = the largest noise value over the picture: scene_merge_toy.edge_thresholds'
    rule), 4-connected regions of non-edge pixels; edge pixels go to the nearest region."""
    z = (D - D.min()) / max(np.ptp(D), 1e-9) * 255
    lap = cv2.Laplacian(z, cv2.CV_64F)
    s = 1.4826 * float(np.median(np.abs(lap - np.median(lap)))) / np.sqrt(20) + 1e-6  # Laplacian of iid noise: var 20 sigma^2
    rng = np.random.default_rng(0)
    noise = np.clip(128 + rng.normal(0, s, z.shape), 0, 255).astype(np.uint8)
    nb = cv2.GaussianBlur(noise, (5, 5), 0).astype(np.float32)
    g = (np.abs(cv2.Sobel(nb, cv2.CV_32F, 1, 0)) + np.abs(cv2.Sobel(nb, cv2.CV_32F, 0, 1))).ravel()
    lo, hi = float(np.quantile(g, 1 - 1e-3)), float(np.quantile(g, 1 - 1.0 / g.size))
    edges = cv2.Canny(cv2.GaussianBlur(z.astype(np.uint8), (5, 5), 0), lo, max(hi, lo + 1)) > 0
    n, lab = cv2.connectedComponents((~edges).astype(np.uint8), connectivity=4)
    _, idx = cv2.distanceTransformWithLabels(edges.astype(np.uint8), cv2.DIST_L2, 3, labelType=cv2.DIST_LABEL_PIXEL)
    nz = np.flatnonzero(~edges.ravel())
    lut = np.zeros(idx.max() + 1, np.int32)
    lut[idx.ravel()[nz]] = lab.ravel()[nz]
    return np.where(edges, lut[idx], lab)


def floor_mask(D, ray_hits_floor):
    """The floor in relative inverse depth: for a plane, inverse depth is exactly linear in the pixel
    coordinates. Fitted robustly over the pixels whose rays meet the floor (robot kinematics); a pixel is
    floor if that linear model explains its D better than 'something else' (uniform over the frame's
    range of D), prior 1/2."""
    ys, xs = np.nonzero(ray_hits_floor)
    if len(xs) < 500:
        return np.zeros(D.shape, bool)
    X = np.stack([np.ones(len(xs)), xs, ys], 1).astype(np.float64)
    c = np.linalg.lstsq(X, D[ys, xs], rcond=None)[0]
    for _ in range(5):
        r = D[ys, xs] - X @ c
        w = 1 / np.maximum(np.abs(r), np.median(np.abs(r)) + 1e-9)
        c = np.linalg.lstsq(X * w[:, None], D[ys, xs] * w, rcond=None)[0]
    V, U = np.mgrid[0:D.shape[0], 0:D.shape[1]]
    pred = c[0] + c[1] * U + c[2] * V
    r = D - pred
    s = 1.4826 * float(np.median(np.abs(r[ray_hits_floor]))) + 1e-9
    l_floor = -0.5 * (r / s) ** 2 - np.log(np.sqrt(2 * np.pi) * s)
    l_other = -np.log(max(np.ptp(D), 1e-9))
    return ray_hits_floor & (l_floor > l_other)


def candidates_seg(D, M, floor=None):
    """The depth regions mostly covered by M are the object's; their pixels outside M are what M left out.
    Floor pixels (and so shadows and reflections on it) are not part of any object's region."""
    lab = depth_segments(D)
    if floor is not None:
        lab = np.where(floor, -1, lab)
    ids, cnt = np.unique(lab[M], return_counts=True)
    tot = np.bincount(lab.ravel()[lab.ravel() >= 0], minlength=lab.max() + 1)
    obj_ids = [i for i, c in zip(ids, cnt) if i >= 0 and c > 0.5 * tot[i]]
    return np.isin(lab, obj_ids) & ~M


def main():
    for world in V1.SEEDS:
        d = np.load(ROOT / f'data/seq029/{world}_s{V1.SEEDS[world]}.npz')
        D = np.load(ROOT / f'data/seq029/depth_{world}.npy')
        S = np.load(ROOT / f'debug/design_031/sam2_{world}.npz')['masks']
        tg = int(d['target_geom'])
        inp = Inputs(d, world)
        K = d['K']
        Vv, Uu = np.mgrid[0:IMG_H, 0:IMG_W].astype(np.float64)
        found = missed = false = 0
        f_bad = f_good_false = n_bad = n_good = 0
        for k in range(D.shape[0]):
            t = (d['seg_id'][k] == tg) & (d['seg_type'][k] == 5)
            M = S[k]
            if t.sum() <= 50 or M.sum() < 30:
                continue
            if SEG:
                R = inp['cam_mat'][k]
                x, y = (Uu - K[0, 2]) / K[0, 0], (Vv - K[1, 2]) / K[1, 1]
                rz = (np.stack([x, -y, -np.ones_like(x)], -1) @ R.T)[..., 2]
                fl = floor_mask(D[k].astype(np.float64), rz < 0) if FLOOR else None
                cand = candidates_seg(D[k].astype(np.float64), M, fl)
            else:
                cand = candidates(D[k].astype(np.float64), M)
            miss = t & ~M
            # ignore the 1 px boundary band (mixed pixels of the 2x render)
            band = cv2.dilate(t.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool) & ~cv2.erode(t.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
            miss &= ~band
            fp = cand & ~t & ~band
            ok = (M & t).sum() / t.sum() >= 0.9 and (M & ~t).sum() / max(1, M.sum()) <= 0.1
            if ok:
                n_good += 1
                f_good_false += fp.sum() > 20
            else:
                n_bad += 1
                f_bad += (cand & miss).sum() >= 0.5 * max(miss.sum(), 1)
            found += (cand & miss).sum()
            missed += miss.sum()
            false += fp.sum()
        print(f'{world:22s} SAM-2-bad frames {n_bad:3d}: >=half of the missed part found in {f_bad:3d} | '
              f'SAM-2-good frames {n_good:3d}: >20 px false added in {f_good_false:3d} | missed px found {found}/{missed}, false px {false}', flush=True)


if __name__ == '__main__':
    main()
