"""Does the hole refinement keep a REAL gap open? Synthetic test (033c): in real frames, a square of
pixels INSIDE the target is replaced by the nearest real floor pixels and removed from the mask (an object
with an opening the floor shows through). Reports the share of the gap the refinement wrongly fills.

  python debug/design_033/refine_gap_test.py
"""
import sys
from pathlib import Path

import cv2
import numpy as np

sys.argv = [sys.argv[0], 'walker_on_wood', '0']
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'debug/design_033'))
import importlib.util  # noqa: E402

src = open(ROOT / 'debug/design_033/refine_proto.py').read().split('\nw = sys.argv[1]')[0]
ns = {'__file__': str(ROOT / 'debug/design_033/refine_proto.py')}
exec(src, ns)
V1 = ns['V1']
refine = ns['refine']
for w in ['walker_on_wood', 'pulsing_light_wood', 'wood_fast', 'tile_approach', 'carpet_rolling', 'plain_crossing']:
    d = np.load(ROOT / f'data/seq029/{w}_s{V1.SEEDS[w]}.npz')
    tg = int(d['target_geom'])
    SID, STY, RGB = d['seg_id'], d['seg_type'], d['noisy']
    fills = []
    for k in range(20, 180, 20):
        if k >= SID.shape[0]:
            break
        t = (SID[k] == tg) & (STY[k] == 5)
        if t.sum() < 300:
            continue
        din = cv2.distanceTransform(t.astype(np.uint8), cv2.DIST_L2, 3)
        floor = SID[k] == 0
        S = int(__import__("os").environ.get("GAP", 10))
        cand = np.argwhere(din > S)  # centres where a 10x10 opening fits inside the object with margin
        if not len(cand):
            continue
        rng = np.random.default_rng(k)
        for cy, cx in cand[rng.choice(len(cand), min(4, len(cand)), replace=False)]:
            y0, x0 = cy - S // 2, cx - S // 2
            # floor patch to show through: the nearest floor square of the same size
            fy, fx = np.nonzero(floor)
            o = np.argsort((fy - cy) ** 2 + (fx - cx) ** 2)
            src = None
            for i in o[::25]:
                a, b = fy[i] - S // 2, fx[i] - S // 2
                if 0 <= a and a + S <= 360 and 0 <= b and b + S <= 640 and floor[a:a + S, b:b + S].all():
                    src = (a, b)
                    break
            if src is None:
                continue
            img = np.asarray(RGB[k], np.uint8).copy()
            img[y0:y0 + S, x0:x0 + S] = img[src[0]:src[0] + S, src[1]:src[1] + S]
            gap = np.zeros_like(t)
            gap[y0:y0 + S, x0:x0 + S] = True
            m = t & ~gap
            r = refine(img, m)
            fills.append(float((r & gap).sum()) / gap.sum())
    f = np.array(fills)
    print(f'{w:20s} gaps {len(f)}: filled share mean {f.mean():.2f}, gaps filled >50%: {(f > 0.5).sum()}', flush=True)
