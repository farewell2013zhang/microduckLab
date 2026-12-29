"""Comparison videos for the 10 runs: left SAM 2 video mode alone, right completed by the three cues
(complete_three_cues.py --samcand --floorpx --split). Magenta = chosen, white line = true outline,
black/white stripes = target pixels not chosen. Upright (camera mounted a quarter turn). H.264.

  python debug/design_032/render_final.py OUT_DIR TMP_DIR
"""
import os
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'debug/design_029'))
sys.path.insert(0, str(ROOT / 'debug/design_027a4'))
import object_check_v1 as V1  # noqa: E402

out_dir, tmp_dir = Path(sys.argv[1]), Path(sys.argv[2])
out_dir.mkdir(parents=True, exist_ok=True)
avcheck = str(Path.home() / '.claude/jobs/f76b1733/tmp/avcheck')
stripes = ((np.add.outer(np.arange(360), np.arange(640)) // 3) % 2).astype(bool)


def draw(rgb, m, t):
    img = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR).copy()
    o = img.copy()
    o[m] = (255, 0, 255)
    img = cv2.addWeighted(o, 0.5, img, 0.5, 0)
    miss = t & ~m
    img[miss & stripes] = (255, 255, 255)
    img[miss & ~stripes] = (0, 0, 0)
    cs, _ = cv2.findContours(t.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cv2.drawContours(img, cs, -1, (255, 255, 255), 1)
    return cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE)  # 360 wide, 640 high


for world in V1.SEEDS:
    d = np.load(ROOT / f'data/seq029/{world}_s{V1.SEEDS[world]}.npz')
    S = np.load(ROOT / f'debug/design_031/sam2_{world}.npz')['masks']
    F = np.load(ROOT / f'debug/design_032/final_{world}.npz')['masks']
    tg = int(d['target_geom'])
    tmp = tmp_dir / f'{world}.mp4'
    w = cv2.VideoWriter(str(tmp), cv2.VideoWriter_fourcc(*'avc1'), 15, (360 * 2 + 6, 640 + 70))
    for k in range(S.shape[0]):
        t = (d['seg_id'][k] == tg) & (d['seg_type'][k] == 5)
        panels = []
        for m in (S[k], F[k]):
            panels.append(draw(d['noisy'][k], m, t))
        img = np.hstack([panels[0], np.zeros((640, 6, 3), np.uint8), panels[1]])
        head = np.zeros((70, img.shape[1], 3), np.uint8)
        cv2.putText(head, f'{world}  frame {k}  t={k / 15:.1f}s', (6, 18), 0, 0.5, (255, 255, 255), 1)
        for i, (name, m) in enumerate((('SAM 2 alone', S[k]), ('+ three cues (final)', F[k]))):
            x = 6 + i * 366
            if t.sum() > 50:
                c, e = (m & t).sum() / t.sum(), (m & ~t).sum() / max(1, m.sum())
                ok = c >= 0.9 and e <= 0.1
                txt, col = f'cover {c:.2f} extra {e:.2f} {"OK" if ok else "WRONG"}', (80, 255, 80) if ok else (80, 80, 255)
            else:
                txt, col = ('target not in view' + (' - OUTPUT!' if m.sum() > 50 else '')), (200, 200, 200)
            cv2.putText(head, name, (x, 40), 0, 0.45, (255, 255, 255), 1)
            cv2.putText(head, txt, (x, 60), 0, 0.42, col, 1)
        w.write(np.vstack([head, img]))
    w.release()
    r = subprocess.run([avcheck, str(tmp)], capture_output=True, text=True).stdout.strip()
    if r.startswith('OK'):
        os.replace(tmp, out_dir / f'{world}.mp4')
    print(world, r[:50], flush=True)
