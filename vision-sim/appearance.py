"""Target appearance (user 2026-11-20, design 051): the lock remembers what the target looks like, so a blob that looks
like the floor around it - its shadow, the floor, a still box - does not replace it on rematch. Appearance only holds a
lock, it never finds one; where target and surroundings look alike (camo) it gives no evidence (unknown).

  T: the target's colour histogram (RGB, 8 levels a channel, 512 bins), B: its surroundings' (a ring 3-8 px outside
  its outline); each with a uniform prior (a colour seen in neither: ratio ~1, no evidence). Started at the lock,
  updated (0.9 old + 0.1 new) on net frames whose rematch was accepted.
  Every 2nd pixel each way is counted (cost). A blob's evidence: sum over its pixels of log(T/B), counted per 5x5 block (one surface's neighbouring pixels are not
  independent): mean x n/25. 'Unlike' when <= -log((1-ALPHA)/ALPHA); only when the target's own pixels pass 'like'
  (>= +log((1-ALPHA)/ALPHA)) on the same models - else the models cannot tell them apart: unknown.
"""
from __future__ import annotations

import cv2
import numpy as np

import motion_evidence as ME

LEVEL = float(np.log((1 - ME.ALPHA) / ME.ALPHA))
BINS = 8
PRIOR = 1.0  # pseudo-count per bin
BLOCK = 25.0  # pixels per independent sample (5x5)
RATE = 0.1


def _idx(rgb, mask):
    q = (rgb[mask] >> 5).astype(np.int32)  # 256 / 8 = 32 per level
    return (q[:, 0] * BINS + q[:, 1]) * BINS + q[:, 2]


def _hist(rgb, mask):
    return np.bincount(_idx(rgb, mask), minlength=BINS ** 3).astype(np.float64)


def ring(mask, inner=3, outer=8):
    m = mask.astype(np.uint8)
    a = cv2.dilate(m, np.ones((2 * outer + 1, 2 * outer + 1), np.uint8)) > 0
    b = cv2.dilate(m, np.ones((2 * inner + 1, 2 * inner + 1), np.uint8)) > 0
    return a & ~b


class Appearance:
    def __init__(self, rgb, mask, others=None):
        self.T = np.zeros(BINS ** 3)
        self.B = np.zeros(BINS ** 3)
        self.update(rgb, mask, others, rate=1.0)

    def update(self, rgb, mask, others=None, rate=RATE):
        mask = mask.astype(bool)
        if not mask.any():
            return
        x, y, w, h = cv2.boundingRect(mask.astype(np.uint8))
        H, W = mask.shape
        x0, y0, x1, y1 = max(x - 9, 0), max(y - 9, 0), min(x + w + 9, W), min(y + h + 9, H)
        m, im = mask[y0:y1, x0:x1], rgb[y0:y1, x0:x1]
        r = ring(m)
        if others is not None:
            r &= ~others[y0:y1, x0:x1].astype(bool)
        t, b = _hist(im[::2, ::2], m[::2, ::2]), _hist(im[::2, ::2], r[::2, ::2])
        t /= max(t.sum(), 1.0)
        b /= max(b.sum(), 1.0)
        self._tab = None
        self.T = (1 - rate) * self.T + rate * t
        self.B = (1 - rate) * self.B + rate * b
        self.n_t, self.n_b = int(m[::2, ::2].sum()), int(r[::2, ::2].sum())

    def _llr(self):
        if getattr(self, "_tab", None) is not None:
            return self._tab
        # probabilities with a uniform prior worth PRIOR counts a bin against the pixels counted
        nt, nb = max(getattr(self, "n_t", 1), 1), max(getattr(self, "n_b", 1), 1)
        pt = (self.T * nt + PRIOR) / (nt + PRIOR * BINS ** 3)
        pb = (self.B * nb + PRIOR) / (nb + PRIOR * BINS ** 3)
        self._tab = np.log(pt / pb)
        return self._tab

    def evidence(self, rgb, mask):
        """sum of log(T/B) over the blob, per 5x5 block"""
        mask = mask[::2, ::2].astype(bool)  # every 2nd pixel each way: 4x fewer, the same blocks counted
        n = int(mask.sum())
        if n == 0:
            return 0.0
        l = self._llr()[_idx(rgb[::2, ::2], mask)]
        return float(l.mean()) * 4 * n / BLOCK

    def unlike(self, rgb, blob, target_now):
        """True: the blob looks like the target's surroundings, not like it; None: the models cannot tell (unknown)"""
        if self.evidence(rgb, target_now) < LEVEL:
            return None
        return self.evidence(rgb, blob) <= -LEVEL
