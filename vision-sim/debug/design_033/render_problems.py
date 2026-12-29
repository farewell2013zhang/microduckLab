"""Render problem frames from saved masks (no model run): left the original image, right what was chosen.
Colours (right): green = chosen and target; magenta = chosen, not target, within 3 px of the outline (allowed);
yellow = target missed within 3 px (allowed); RED = target missed deeper than 3 px; BLUE = chosen more than
3 px outside the target (both count as wrong). White line = true outline. Top: whole frame; bottom: zoom (up to x8).

  python debug/design_033/render_problems.py world:frame [...]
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

OUT = ROOT / 'samples/design_033/problem_frames'
TOL = 3


def overlay(rgb, t, m):
    din = cv2.distanceTransform(t.astype(np.uint8), cv2.DIST_L2, 3)
    dot = cv2.distanceTransform((~t).astype(np.uint8), cv2.DIST_L2, 3)
    o = rgb.copy()
    o[m & t] = (0.5 * o[m & t] + [0, 110, 0]).astype(np.uint8)
    o[m & ~t] = (255, 0, 255)
    o[t & ~m] = (255, 255, 0)
    nh, lh = cv2.connectedComponents((~m).astype(np.uint8), connectivity=4)
    hole = (lh > 0) & ~np.isin(lh, np.unique(np.r_[lh[0], lh[-1], lh[:, 0], lh[:, -1]]))
    o[t & ~m & (din > TOL)] = (255, 0, 0)
    o[m & ~t & (dot > TOL)] = (0, 0, 255)
    cs, _ = cv2.findContours(t.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    return o, cs


def render_frame(w, k, rgb, t, m, note='', out_dir=None):
    """Save original | result (whole frame on top, zoom below) for one frame; returns the path."""
    od = OUT if out_dir is None else out_dir
    od.mkdir(parents=True, exist_ok=True)
    rgb = np.asarray(rgb, np.uint8)
    o, cs = overlay(rgb, t, m)
    full = np.hstack([rgb, np.full((IMG_H, 6, 3), 255, np.uint8), o])
    ys, xs = np.nonzero(t | m)
    y0, y1, x0, x1 = max(ys.min() - 8, 0), min(ys.max() + 9, IMG_H), max(xs.min() - 8, 0), min(xs.max() + 9, IMG_W)
    s = max(1, min(8, 640 // max(x1 - x0, 1), 480 // max(y1 - y0, 1)))
    zi = cv2.resize(rgb[y0:y1, x0:x1], None, fx=s, fy=s, interpolation=cv2.INTER_NEAREST)
    zo = cv2.resize(o[y0:y1, x0:x1], None, fx=s, fy=s, interpolation=cv2.INTER_NEAREST)
    cs_z = [((c - [x0, y0]) * s + s // 2).astype(np.int32) for c in cs]
    cv2.drawContours(zo, cs_z, -1, (255, 255, 255), 1)
    zoom = np.hstack([zi, np.full((zi.shape[0], 6, 3), 255, np.uint8), zo])
    W = max(full.shape[1], zoom.shape[1])

    def pad(im):
        return np.hstack([im, np.zeros((im.shape[0], W - im.shape[1], 3), np.uint8)])
    img = np.vstack([pad(full), np.full((6, W, 3), 255, np.uint8), pad(zoom)])
    cv2.putText(img, f'{w} f{k} {note}', (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    path = od / f'{w}_f{k:03d}.png'
    cv2.imwrite(str(path), cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
    return path


if __name__ == '__main__':
    for a in sys.argv[1:]:
        w, k = a.split(':')
        k = int(k)
        d = np.load(ROOT / f'data/seq029/{w}_s{V1.SEEDS[w]}.npz')
        tg = int(d['target_geom'])
        t = (d['seg_id'][k] == tg) & (d['seg_type'][k] == 5)
        m = np.load(ROOT / f'debug/design_033/v3_{w}.npz')['masks'][k]
        print(render_frame(w, k, d['noisy'][k], t, m))
