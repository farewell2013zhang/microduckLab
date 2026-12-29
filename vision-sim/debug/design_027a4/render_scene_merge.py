"""Video of the scene-layer check: per frame three panels, cropped around the target.

Edge thresholds from this frame's noise in all three.
Left: the target's own region only (roughly what the main tracker does now).
Middle: earlier rule, each adjacent merge needs 1 - alpha; pieces under 20 px skipped.
Right: new rule, each piece takes its most likely explanation (neighbours as prior, colour, motion,
ramp/step), no size cut-off.
White line: true outline. Cyan: the chosen region. Numbers: cover / extra.

  python debug/design_027a4/render_scene_merge.py OUT.mp4
"""

import math
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import scene_merge_toy as M


def merged_surface(rgb, prev_w, truth, thr, sigma):
    """seed only, the earlier rule (1 - alpha per merge), the new rule (best explanation)."""
    lab = M.split_two_materials(rgb, M.regions(rgb, thr, sigma if M.SUPERPIXELS else None))
    ids, counts = np.unique(lab[truth], return_counts=True)
    seed_id = ids[np.argmax(counts)]
    seed = lab == seed_id
    old, _ = M.grow_surface(rgb, prev_w, lab, seed_id, seed, sigma, old_gate=True)
    new, _ = M.grow_surface(rgb, prev_w, lab, seed_id, seed, sigma)
    return seed, old, new


def panel(rgb, truth, mask, title, win):
    o = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR).copy()
    o[mask] = (0.45 * o[mask] + 0.55 * np.array([255, 255, 0])).astype(np.uint8)
    cs, _ = cv2.findContours(truth.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cv2.drawContours(o, cs, -1, (255, 255, 255), 1)
    crop = cv2.resize(o[win], (300, 240), interpolation=cv2.INTER_NEAREST)
    cover = (mask & truth).sum() / truth.sum()
    extra = (mask & ~truth).sum() / max(1, mask.sum())
    ok = cover >= 0.9 and extra <= 0.1
    head = np.zeros((44, 300, 3), np.uint8)
    cv2.putText(head, title, (5, 16), 0, 0.42, (255, 255, 255), 1)
    cv2.putText(head, f'cover {cover:.2f}  extra {extra:.2f}  {"OK" if ok else "WRONG"}', (5, 36), 0, 0.45,
                (80, 255, 80) if ok else (80, 80, 255), 1)
    return np.vstack([head, crop])


def main():
    out = sys.argv[1]
    writer = None
    for name, seed in M.RUNS:
        for k, prev, rgb, Hm, truth in M.frames_of(name, seed, set(M.FRAMES)):
            if truth.sum() < 200:
                continue
            prev_w = cv2.warpPerspective(prev, Hm, (640, 360))
            M.V_TARGET[0] = M.target_shift(rgb, prev_w, truth)
            M.TARGET_REF[0] = truth
            sigma = float(np.median(np.abs(rgb.astype(np.float32) - prev_w.astype(np.float32)))) / 0.954 / math.sqrt(2) + 0.5
            seed, old, new = merged_surface(rgb, prev_w, truth, M.edge_thresholds(rgb, prev_w), sigma)
            ys, xs = np.nonzero(truth)
            r = int(max(ys.max() - ys.min(), xs.max() - xs.min()) * 0.9) + 20
            cy, cx = int(ys.mean()), int(xs.mean())
            win = np.s_[max(0, cy - r):cy + r, max(0, cx - int(r * 1.25)):cx + int(r * 1.25)]
            row = np.hstack([panel(rgb, truth, seed, 'target region only (tracker now)', win),
                             np.zeros((284, 6, 3), np.uint8),
                             panel(rgb, truth, old, 'OLD: each merge needs 99.9%', win),
                             np.zeros((284, 6, 3), np.uint8),
                             panel(rgb, truth, new, 'NEW: each piece, best explanation', win)])
            top = np.zeros((30, row.shape[1], 3), np.uint8)
            cv2.putText(top, f'{name}  frame {k}    white = true outline, cyan = chosen region', (6, 20), 0, 0.5, (0, 220, 255), 1)
            img = np.vstack([top, row])
            if writer is None:
                writer = cv2.VideoWriter(out, cv2.VideoWriter_fourcc(*'avc1'), 1, (img.shape[1], img.shape[0]))
            writer.write(img)
            print(name, k, flush=True)
    writer.release()


if __name__ == '__main__':
    main()
