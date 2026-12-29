"""Calibration (truth only to measure, declared): how far apart in chromaticity are the parts (colour
regions >= 20 px) of one object, against its largest part? And how far is the floor next to it?"""
import math, sys
from pathlib import Path
import cv2, numpy as np
ROOT = Path(__file__).resolve().parents[2]
for p in ('debug/design_032', 'debug/design_029', 'debug/design_027a4'):
    sys.path.insert(0, str(ROOT / p))
import object_check_v1 as V1
import scene_merge_toy as M_
same, floor_ = [], []
for world in V1.SEEDS:
    d = np.load(ROOT / f'data/seq029/{world}_s{V1.SEEDS[world]}.npz'); tg = int(d['target_geom']); ws = []
    for k in range(4, d['noisy'].shape[0], 10):
        t = (d['seg_id'][k] == tg) & (d['seg_type'][k] == 5)
        if t.sum() < 400: continue
        rgb = d['noisy'][k]; f = rgb.astype(np.float64) + 1; c = f[..., :2] / f.sum(2, keepdims=True)
        lab = M_.regions(rgb, M_.edge_thresholds(rgb, d['noisy'][k - 1]))
        ids, cnt = np.unique(lab[t], return_counts=True)
        parts = [(n, c[t & (lab == i)].mean(0)) for i, n in zip(ids, cnt) if n >= 20 and n > 0.8 * (lab == i).sum()]
        if len(parts) < 1: continue
        big = max(parts, key=lambda p: p[0])[1]
        for n, cc in parts:
            if cc is not big: ws.append(float(np.hypot(*(cc - big)))); same.append(ws[-1])
        ring = cv2.dilate(t.astype(np.uint8), np.ones((15, 15), np.uint8)).astype(bool) & ~t & (d['seg_id'][k] == 0)
        if ring.sum() > 50: floor_.append(float(np.hypot(*(c[ring].mean(0) - big))))
    print(f'{world:22s} other parts vs largest part: n {len(ws)}, median {np.median(ws) if ws else np.nan:.4f}, 90% {np.quantile(ws, .9) if ws else np.nan:.4f}, max {max(ws) if ws else np.nan:.4f}', flush=True)
s = np.array(same); print(f'ALL same object: median {np.median(s):.4f} 90% {np.quantile(s, .9):.4f} 99% {np.quantile(s, .99):.4f} max {s.max():.4f}; rms {np.sqrt((s**2).mean()):.4f} | floor next to it: median {np.median(floor_):.4f} 10% {np.quantile(floor_, .1):.4f} min {min(floor_):.4f}')

# two-component 2-D Gaussian mixture for the offset of a part from its object's largest part (EM on the
# radial distances: Rayleigh components)
w = np.array([0.5, 0.5]); sg = np.array([0.005, 0.05])
for _ in range(200):
    p = w * s[:, None] / sg ** 2 * np.exp(-s[:, None] ** 2 / (2 * sg ** 2))
    r = p / p.sum(1, keepdims=True)
    w = r.mean(0); sg = np.sqrt((r * s[:, None] ** 2).sum(0) / (2 * r.sum(0)))
print('mixture: weights', w.round(3), 'sigmas', sg.round(4))
