"""Design 031, step 1: how well does SAM 2 (video mode, tiny, CPU) follow the target, given a correct
first prompt? An UPPER-BOUND test of the network part: the first prompt is the true box at the first
frame the target is visible (in the real system it must come from motion detection). Truth otherwise
only scores.

  python debug/design_031/sam2_track.py world [n_frames]   (moving-head runs, data/seq029)
  -> debug/design_031/sam2_<world>.npz (masks), per-frame cover / extra printed
"""

import os
import sys
import tempfile
import time
from pathlib import Path

import cv2
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from frame_size import HEIGHT as IMG_H, WIDTH as IMG_W  # noqa: E402
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'debug/design_029'))
sys.path.insert(0, str(ROOT / 'debug/design_027a4'))
import object_check_v1 as V1  # noqa: E402

CKPT = Path.home() / 'MicroduckLab/models_cache/sam2.1_hiera_tiny.pt'
CFG = 'configs/sam2.1/sam2.1_hiera_t.yaml'


def main():
    args = [a for a in sys.argv[1:] if not a.startswith('--')]
    world = args[0]
    nmax = int(args[1]) if len(args) > 1 else 10 ** 9
    from sam2.build_sam import build_sam2_video_predictor
    torch.set_num_threads(4)
    pred = build_sam2_video_predictor(CFG, str(CKPT), device='cpu')
    d = np.load(ROOT / f'data/seq029/{world}_s{V1.SEEDS[world]}.npz')
    tg = int(d['target_geom'])
    truth = (d['seg_id'] == tg) & (d['seg_type'] == 5)
    n = min(d['noisy'].shape[0], nmax)
    first = next(k for k in range(n) if truth[k].sum() > 50)
    tmp = tempfile.mkdtemp(dir=os.environ.get('CLAUDE_JOB_DIR', '/tmp') + '/tmp')
    for k in range(first, n):
        cv2.imwrite(f'{tmp}/{k - first:05d}.jpg', cv2.cvtColor(d['noisy'][k], cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 95])
    ys, xs = np.nonzero(truth[first])
    box = np.array([xs.min(), ys.min(), xs.max(), ys.max()], np.float32)
    masks = np.zeros((n, IMG_H, IMG_W), bool)
    t0 = time.time()
    with torch.inference_mode():
        state = pred.init_state(video_path=tmp, offload_video_to_cpu=True, offload_state_to_cpu=True)
        if '--points' in sys.argv:
            # extra positive points from the box only (centre and 25 % in from each side): 'the whole thing in this box'
            x0, y0, x1, y1 = box
            cx, cy, w4, h4 = (x0 + x1) / 2, (y0 + y1) / 2, (x1 - x0) / 4, (y1 - y0) / 4
            pts = np.array([[cx, cy], [cx - w4, cy], [cx + w4, cy], [cx, cy - h4], [cx, cy + h4]], np.float32)
            pred.add_new_points_or_box(state, frame_idx=0, obj_id=1, box=box, points=pts, labels=np.ones(len(pts), np.int32))
        else:
            pred.add_new_points_or_box(state, frame_idx=0, obj_id=1, box=box)
        for fi, ids, logits in pred.propagate_in_video(state):
            masks[first + fi] = (logits[0, 0] > 0).cpu().numpy()
    dt = time.time() - t0
    ok = vis = 0
    for k in range(first, n):
        t = truth[k]
        m = masks[k]
        if t.sum() > 50:
            vis += 1
            c = (m & t).sum() / t.sum()
            e = (m & ~t).sum() / max(1, m.sum())
            ok += c >= 0.9 and e <= 0.1
    print(f'{world}: frames {first}..{n - 1}, {dt / max(n - first, 1):.2f} s/frame, visible {vis}, cover>=0.9&extra<=0.1 {ok} ({100 * ok / max(vis, 1):.0f}%); output while not visible: {sum(1 for k in range(first, n) if truth[k].sum() <= 50 and masks[k].sum() > 50)}', flush=True)
    np.savez_compressed(ROOT / f'debug/design_031/sam2_{world}{"_points" if "--points" in sys.argv else ""}.npz', masks=masks, first=first)


if __name__ == '__main__':
    main()
