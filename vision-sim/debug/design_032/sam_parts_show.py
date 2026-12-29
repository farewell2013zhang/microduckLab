"""Show every distinct region SAM 2 returns for point prompts just outside its own video mask (one frame).
Regions (the part outside the mask) are grouped when they overlap >= 90 % (IoU); each group is drawn
filled and numbered, with how many points/levels gave it. Truth only scores.

  python debug/design_032/sam_parts_show.py world frame  -> samples/design_032/sam_parts/<world>_f<k>.png
"""
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).parent))
import sam_parts_check as SPC  # noqa: E402

_args = [a for a in sys.argv[1:] if not a.startswith('--')]
world, k = _args[0], int(_args[1])
from sam2.build_sam import build_sam2
from sam2.sam2_image_predictor import SAM2ImagePredictor
import sam2_cpu_cc  # noqa: F401  CPU connected components for SAM 2's own post-processing
CLEAN = '--clean' in sys.argv
# SAM 2's own small-region post-processing, area in its low-res mask pixels; 8 = its video default
CLEAN_AREA = 8
torch.set_num_threads(4)
pred = SAM2ImagePredictor(build_sam2(SPC.CFG, str(SPC.CKPT), device='cpu'), max_hole_area=CLEAN_AREA if CLEAN else 0.0, max_sprinkle_area=CLEAN_AREA if CLEAN else 0.0)
d = np.load(ROOT / f'data/seq029/{world}_s{SPC.V1.SEEDS[world]}.npz')
M = np.load(ROOT / f'debug/design_031/sam2_{world}.npz')['masks'][k]
tg = int(d['target_geom'])
t = (d['seg_id'][k] == tg) & (d['seg_type'][k] == 5)
miss = t & ~M
rgb = np.ascontiguousarray(d['noisy'][k])
with torch.inference_mode():
    pred.set_image(rgb)
cs, _ = cv2.findContours(M.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
c = max(cs, key=len)[:, 0]
dout = cv2.distanceTransform((~M).astype(np.uint8), cv2.DIST_L2, 3)
gy, gx = np.gradient(cv2.GaussianBlur(dout, (5, 5), 0))
groups = []  # dict(mask, hits=[(pt, level, score)])
pts = []
for i in range(0, len(c), SPC.STEP):
    x, y = c[i]
    n = np.array([gx[y, x], gy[y, x]]); n /= max(np.linalg.norm(n), 1e-6)
    px, py = int(round(x + SPC.OFFSET * n[0])), int(round(y + SPC.OFFSET * n[1]))
    if not (0 <= px < 640 and 0 <= py < 360) or M[py, px]:
        continue
    pts.append((px, py))
    with torch.inference_mode():
        masks, scores, _ = pred.predict(point_coords=np.array([[px, py]], np.float32), point_labels=np.array([1]), multimask_output=True)
    for lvl, (m, sc) in enumerate(zip(masks.astype(bool), scores)):
        new = m & ~M
        if new.sum() < 10:
            continue
        for g in groups:
            iou = (g['mask'] & new).sum() / (g['mask'] | new).sum()
            if iou >= 0.9:
                g['hits'].append((len(pts), lvl, float(sc)))
                break
        else:
            groups.append(dict(mask=new, hits=[(len(pts), lvl, float(sc))]))
groups.sort(key=lambda g: g['mask'].sum())
LVL = ['small', 'medium', 'large']
rng = np.random.default_rng(3)
pal = [tuple(int(v) for v in rng.integers(60, 255, 3)) for _ in groups]
ys, xs = np.nonzero(t | M)
y0, y1, x0, x1 = max(0, ys.min() - 60), min(360, ys.max() + 60), max(0, xs.min() - 60), min(640, xs.max() + 60)
base = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
cs_t, _ = cv2.findContours(t.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
tiles = []
per_row = 4
lines = [f'{world} frame {k}: SAM 2 answers to {len(pts)} points just outside its own mask (red dots); {len(groups)} distinct regions',
         'each tile: one region filled (outside the mask), cyan = SAM 2 video mask, white line = true outline']
for gi, g in enumerate(groups):
    img = base.copy(); o = img.copy()
    o[M] = (255, 255, 0); o[g['mask']] = pal[gi]
    img = cv2.addWeighted(o, 0.6, img, 0.4, 0)
    cv2.drawContours(img, cs_t, -1, (255, 255, 255), 1)
    for p in pts:
        cv2.circle(img, p, 1, (0, 0, 255), -1)
    crop = img[y0:y1, x0:x1]
    s = 240 / max(crop.shape[:2])
    crop = cv2.resize(crop, (int(crop.shape[1] * s), int(crop.shape[0] * s)), interpolation=cv2.INTER_NEAREST)
    can = np.zeros((262, 240, 3), np.uint8); can[22:22 + crop.shape[0], :crop.shape[1]] = crop[:240, :240]
    got = (g['mask'] & miss).sum() / max(miss.sum(), 1)
    junk = (g['mask'] & ~t).sum() / g['mask'].sum()
    cv2.putText(can, f'#{gi + 1}: {g["mask"].sum()} px', (4, 15), 0, 0.42, (255, 255, 255), 1)
    tiles.append(can)
    lv = {}
    for _, l_, sc in g['hits']:
        lv.setdefault(LVL[l_], []).append(sc)
    lines.append(f'#{gi + 1:2d}: {g["mask"].sum():6d} px | {100 * got:3.0f}% of the missed dark face, {100 * junk:3.0f}% not target | given by {len(g["hits"])} answers: '
                 + ', '.join(f'{k_} x{len(v)} (score {min(v):.2f}-{max(v):.2f})' for k_, v in lv.items()))
while len(tiles) % per_row:
    tiles.append(np.zeros_like(tiles[0]))
grid = np.vstack([np.hstack(tiles[i:i + per_row]) for i in range(0, len(tiles), per_row)])
leg = np.zeros((10 + 16 * len(lines), grid.shape[1], 3), np.uint8)
for i, l in enumerate(lines):
    cv2.putText(leg, l, (4, 14 + 16 * i), 0, 0.36, (220, 220, 220), 1)
out = ROOT / 'samples/design_032/sam_parts'
out.mkdir(parents=True, exist_ok=True)
cv2.imwrite(str(out / f'{world}_f{k:03d}{"_clean" if CLEAN else ""}.png'), np.vstack([grid, leg]))
print('\n'.join(lines))

# simple figure: a few chosen regions, one per panel, large, with a plain description
PICK = [(2, 'the dark face of the box (what SAM 2 left out): RIGHT'),
        (4, 'dark face + top of the white box: MIXED'),
        (3, 'the white box: another object'),
        (21, 'dark face + far wall and clutter: MIXED'),
        (27, 'the floor: background')]
tiles = []
for num, text in PICK:
    if num > len(groups):
        continue
    g = groups[num - 1]
    img = base.copy(); o = img.copy()
    o[M] = (255, 255, 0); o[g['mask']] = (0, 0, 255)
    img = cv2.addWeighted(o, 0.55, img, 0.45, 0)
    cv2.drawContours(img, cs_t, -1, (255, 255, 255), 1)
    crop = img[y0:y1, x0:x1]
    s_ = 380 / max(crop.shape[:2])
    crop = cv2.resize(crop, (int(crop.shape[1] * s_), int(crop.shape[0] * s_)), interpolation=cv2.INTER_NEAREST)
    can = np.zeros((420, 380, 3), np.uint8); can[40:40 + crop.shape[0], :crop.shape[1]] = crop[:380, :380]
    cv2.putText(can, f'#{num}: {text}', (4, 16), 0, 0.38, (255, 255, 255), 1)
    cv2.putText(can, f'red = this region ({g["mask"].sum()} px); cyan = SAM 2 mask', (4, 33), 0, 0.36, (200, 200, 200), 1)
    tiles.append(can)
cv2.imwrite(str(out / f'{world}_f{k:03d}_simple{"_clean" if CLEAN else ""}.png'), np.hstack(tiles))
