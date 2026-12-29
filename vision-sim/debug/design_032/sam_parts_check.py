"""Can SAM 2, asked with a point just outside its own video mask, give the part it left out (the dark
face) as a clean region - not merged with the floor? Points are placed only from the mask's outline
(every STEP px along it, OFFSET px outside); truth only scores what comes back.

  python debug/design_032/sam_parts_check.py world:frame [...]
"""

import os
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'debug/design_029'))
sys.path.insert(0, str(ROOT / 'debug/design_027a4'))
import object_check_v1 as V1  # noqa: E402

CKPT = Path.home() / 'MicroduckLab/models_cache/sam2.1_hiera_tiny.pt'
CFG = 'configs/sam2.1/sam2.1_hiera_t.yaml'
STEP, OFFSET = 10, 4


def main():
    from sam2.build_sam import build_sam2
    from sam2.sam2_image_predictor import SAM2ImagePredictor
    torch.set_num_threads(4)
    pred = SAM2ImagePredictor(build_sam2(CFG, str(CKPT), device='cpu'))
    out_dir = Path(os.environ.get('CLAUDE_JOB_DIR', '/tmp')) / 'tmp'
    for a in sys.argv[1:]:
        world, k = a.split(':')
        k = int(k)
        d = np.load(ROOT / f'data/seq029/{world}_s{V1.SEEDS[world]}.npz')
        M = np.load(ROOT / f'debug/design_031/sam2_{world}.npz')['masks'][k]
        tg = int(d['target_geom'])
        t = (d['seg_id'][k] == tg) & (d['seg_type'][k] == 5)
        miss = t & ~M
        rgb = np.ascontiguousarray(d['noisy'][k])
        with torch.inference_mode():
            pred.set_image(rgb)
        cs, _ = cv2.findContours(M.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        c = max(cs, key=len)[:, 0]
        # outward normal by the distance transform gradient
        dout = cv2.distanceTransform((~M).astype(np.uint8), cv2.DIST_L2, 3)
        gy, gx = np.gradient(cv2.GaussianBlur(dout, (5, 5), 0))
        best = None
        rows = []
        for i in range(0, len(c), STEP):
            x, y = c[i]
            n = np.array([gx[y, x], gy[y, x]])
            n = n / max(np.linalg.norm(n), 1e-6)
            px, py = int(round(x + OFFSET * n[0])), int(round(y + OFFSET * n[1]))
            if not (0 <= px < 640 and 0 <= py < 360) or M[py, px]:
                continue
            with torch.inference_mode():
                masks, scores, _ = pred.predict(point_coords=np.array([[px, py]], np.float32), point_labels=np.array([1]), multimask_output=True)
            for lvl, (m, sc) in enumerate(zip(masks.astype(bool), scores)):
                new = m & ~M
                if new.sum() == 0:
                    continue
                got = (new & miss).sum() / max(miss.sum(), 1)       # share of the missed part it brings
                junk = (new & ~t).sum() / max(new.sum(), 1)          # share of what it adds that is not target
                rows.append((px, py, lvl, float(sc), int(new.sum()), got, junk))
                if junk <= 0.1 and (best is None or got > best[5]):
                    best = (px, py, lvl, float(sc), int(new.sum()), got, junk, m)
        print(f'{world} {k}: missed {miss.sum()} px; points tried {len(rows) // 3}; '
              + (f'best clean part: point ({best[0]},{best[1]}) level {best[2]} score {best[3]:.2f}: adds {best[4]} px, '
                 f'{100 * best[5]:.0f}% of the missed part, {100 * best[6]:.0f}% not target' if best else 'no clean part (every answer adds >10% non-target)'), flush=True)
        good = [r for r in rows if r[6] <= 0.1 and r[5] >= 0.5]
        mixed = [r for r in rows if r[5] >= 0.5 and r[6] > 0.1]
        print(f'   answers bringing >=half of the missed part: clean {len(good)}, mixed with non-target {len(mixed)}')
        if best:
            img = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR).copy()
            o = img.copy()
            o[M] = (255, 255, 0)
            o[best[7] & ~M] = (0, 165, 255)
            img = cv2.addWeighted(o, 0.5, img, 0.5, 0)
            cv2.circle(img, (best[0], best[1]), 3, (0, 0, 255), -1)
            cs_t, _ = cv2.findContours(t.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            cv2.drawContours(img, cs_t, -1, (255, 255, 255), 1)
            cv2.imwrite(str(out_dir / f'samparts_{world}_{k}.png'), img)


if __name__ == '__main__':
    main()
