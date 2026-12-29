"""Prototype (033c): pixel-level refinement of the completed mask along its outline and in its holes, by a
graph cut (OpenCV GrabCut: colour GMMs of object and surroundings + edge-aware smoothness). Only the band of
BAND px either side of the outline and the enclosed holes are open; deeper inside stays object, further out
stays not-object. Runs on saved masks (v3_<world>.npz), image only; truth scores.

  python debug/design_033/refine_proto.py world [band]
"""
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'debug/design_029'))
sys.path.insert(0, str(ROOT / 'debug/design_027a4'))
import object_check_v1 as V1  # noqa: E402

TOL = 3
BAND = int(sys.argv[2]) if len(sys.argv) > 2 else 2  # measured cue blur ~1 px + 1 px cut discretisation


def holes_of(m):
    nh, lh = cv2.connectedComponents((~m).astype(np.uint8), connectivity=4)
    edge = np.unique(np.r_[lh[0], lh[-1], lh[:, 0], lh[:, -1]])
    return (lh > 0) & ~np.isin(lh, edge)


def eye_errors(m, t):
    din = cv2.distanceTransform(t.astype(np.uint8), cv2.DIST_L2, 3)
    dot = cv2.distanceTransform((~t).astype(np.uint8), cv2.DIST_L2, 3)
    return t & ~m & ((din > TOL) | holes_of(m)), m & ~t & (dot > TOL)


def refine(rgb, m):
    if m.sum() < 30:
        return m
    hol = holes_of(m)
    din = cv2.distanceTransform(m.astype(np.uint8), cv2.DIST_L2, 3)
    dout = cv2.distanceTransform((~m).astype(np.uint8), cv2.DIST_L2, 3)
    ys, xs = np.nonzero(m)
    h, w = int(np.ptp(ys)) + 1, int(np.ptp(xs)) + 1
    y0, y1 = max(ys.min() - h // 2, 0), min(ys.max() + h // 2 + 1, 360)
    x0, x1 = max(xs.min() - w // 2, 0), min(xs.max() + w // 2 + 1, 640)
    g = np.full(m.shape, cv2.GC_BGD, np.uint8)
    g[m] = cv2.GC_FGD
    g[m & (din <= BAND)] = cv2.GC_PR_FGD
    g[~m & (dout <= BAND)] = cv2.GC_PR_BGD
    g[hol] = cv2.GC_PR_BGD
    gc = np.ascontiguousarray(g[y0:y1, x0:x1])
    img = np.ascontiguousarray(cv2.cvtColor(rgb[y0:y1, x0:x1], cv2.COLOR_RGB2BGR))
    bg, fg = np.zeros((1, 65), np.float64), np.zeros((1, 65), np.float64)
    cv2.setRNGSeed(0)
    cv2.grabCut(img, gc, None, bg, fg, 3, cv2.GC_INIT_WITH_MASK)
    out = m.copy()
    out[y0:y1, x0:x1] = (gc == cv2.GC_FGD) | (gc == cv2.GC_PR_FGD)
    return out


w = sys.argv[1]
d = np.load(ROOT / f'data/seq029/{w}_s{V1.SEEDS[w]}.npz')
tg = int(d["target_geom"]); SID, STY, RGB = d["seg_id"], d["seg_type"], d["noisy"]
M = np.load(ROOT / f'debug/design_033/v3_{w}.npz')['masks']
b0 = b1 = 0
for k in range(1, M.shape[0]):
    t = (SID[k] == tg) & (STY[k] == 5)
    if t.sum() <= 50 or M[k].sum() < 30:
        continue
    r = refine(np.asarray(RGB[k], np.uint8), M[k])
    e0 = [int(a.sum()) for a in eye_errors(M[k], t)]
    e1 = [int(a.sum()) for a in eye_errors(r, t)]
    b0 += sum(e0) > 0
    b1 += sum(e1) > 0
    if sum(e0) or sum(e1):
        print(f'  f{k}: before miss/far {e0}  after {e1}', flush=True)
print(f'{w}: wrong frames before {b0}, after refine (band {BAND}) {b1}')
