"""Design 043 (user, 2026-11-17): the net predicts on colour boundaries - what each boundary is and on which side the
moving solid is (ownership); regions between colour edges are filled by the outline's votes.

Labels (from the truth labels already made by datagen.py):
  kind 0  a mover's outline: pixels on either side of the moving mask's border (inside and outside, 4-neighbours)
  kind 1  the movers' light's outline: the same around the light bit, where not a mover's outline
  kind 2  anything else (other edges and none: the fill reads only kind 0; the stored scenes are noise-free, so an
          'other edge' class from their gradients was mostly texture)
  ownership: a unit vector towards the mover (the gradient of the smoothed moving mask), on kind-0 pixels

Fill: around the net's outline evidence, colour regions; each region's border pixels vote, weighted by the log-odds of
'a mover's outline' (only where > 0): the pixel 2 px along its ownership lies in the region -> inside (+), elsewhere ->
outside (-). A region is the mover's when the sum is > 0; no votes: unknown, not taken; a region reaching the window's
inner edge: unknown.
"""

from __future__ import annotations

import cv2
import numpy as np

import motion_evidence as ME

_LEVEL2 = ME.chi2_level(ME.ALPHA, 2)
_MED2 = ME.chi2_level(0.5, 2)
K4 = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], np.uint8)


def colour_edges(rgb):
    """Edges: per colour channel, where the gradient (3x3 Sobel) is a local maximum across the edge (non-maximum
    suppression, as Canny) and beyond chi2(alpha, 2) units of the channel's median gradient (its noise and fine
    texture); united over the channels. Smooth shading (a ball's light-to-dark side) has no maximum across it and is
    no edge (before: any gradient beyond the level was an edge, and a shaded ball became one thick edge band)."""
    out = np.zeros(rgb.shape[:2], bool)
    for c in range(3):
        ch = np.ascontiguousarray(rgb[..., c])
        f = ch.astype(np.float32)
        g2 = cv2.Sobel(f, cv2.CV_32F, 1, 0) ** 2 + cv2.Sobel(f, cv2.CV_32F, 0, 1) ** 2
        unit = max(float(np.median(g2)) / _MED2, 1e-3)
        t = float(np.sqrt(unit * _LEVEL2))  # on the gradient's magnitude (L2), one level: no hysteresis
        out |= cv2.Canny(ch, t, t, apertureSize=3, L2gradient=True) > 0
    return out


def _rim(mask):
    m = mask.astype(np.uint8)
    return (cv2.dilate(m, K4) > 0) & ~(cv2.erode(m, K4) > 0)


def labels(cls, light, rgb):
    """-> kind (h, w) uint8, ownership (h, w, 2) float32 (unit on kind 0, else 0)."""
    moving = cls == 1
    kind = np.full(cls.shape, 2, np.uint8)
    kind[_rim(light.astype(bool) & ~moving) & ~moving] = 1
    outline = _rim(moving)
    kind[outline] = 0
    own = np.zeros(cls.shape + (2,), np.float32)
    if outline.any():
        sm = cv2.GaussianBlur(moving.astype(np.float32), (0, 0), 1.5)
        gx, gy = cv2.Sobel(sm, cv2.CV_32F, 1, 0), cv2.Sobel(sm, cv2.CV_32F, 0, 1)
        n = np.sqrt(gx**2 + gy**2)
        ok = outline & (n > 1e-6)
        own[ok, 0], own[ok, 1] = gx[ok] / n[ok], gy[ok] / n[ok]
        kind[outline & ~ok] = 2  # no direction: left out (a lone pixel)
    return kind, own


def fill(rgb, lo_outline, own, seeds):
    """rgb uint8 (h, w, 3); lo_outline: log-odds of 'a mover's outline' at equal priors (the balanced output: the votes
    compare the two sides of one boundary, the prior is the same for both) (h, w); own (h, w, 2) the net's
    ownership; seeds bool (h, w): where to look (the outline evidence). -> bool (h, w)."""
    H, W = lo_outline.shape
    out = np.zeros((H, W), bool)
    n, _, stats, _ = cv2.connectedComponentsWithStats(seeds.astype(np.uint8))
    for k in range(1, n):
        x, y, bw, bh, _a = stats[k]
        pad = max(bw, bh)
        x0, x1, y0, y1 = max(0, x - pad), min(W, x + bw + pad), max(0, y - pad), min(H, y + bh + pad)
        edge = colour_edges(rgb[y0:y1, x0:x1])
        m, reg = cv2.connectedComponents((~edge).astype(np.uint8), connectivity=4)
        pr = np.pad(reg, 1, mode="edge")
        border = (reg > 0) & ((pr[:-2, 1:-1] != reg) | (pr[2:, 1:-1] != reg) | (pr[1:-1, :-2] != reg) | (pr[1:-1, 2:] != reg))
        ys, xs = np.nonzero(border)
        w = np.maximum(lo_outline[y0:y1, x0:x1][ys, xs], 0.0)
        o = own[y0:y1, x0:x1][ys, xs]
        nrm = np.maximum(np.linalg.norm(o, axis=1), 1e-6)
        tx = np.clip(np.round(xs + 2 * o[:, 0] / nrm).astype(int), 0, x1 - x0 - 1)
        ty = np.clip(np.round(ys + 2 * o[:, 1] / nrm).astype(int), 0, y1 - y0 - 1)
        r = reg[ys, xs]
        sign = np.where(reg[ty, tx] == r, 1.0, -1.0)
        vote = np.bincount(r, w * sign, m)
        voted = np.bincount(r, w, m) > 0
        touch = np.zeros(m, bool)
        if y0 > 0:
            touch[np.unique(reg[0, :])] = True
        if y1 < H:
            touch[np.unique(reg[-1, :])] = True
        if x0 > 0:
            touch[np.unique(reg[:, 0])] = True
        if x1 < W:
            touch[np.unique(reg[:, -1])] = True
        take = (vote > 0) & voted & ~touch
        take[0] = False
        if take.any():
            out[y0:y1, x0:x1] |= cv2.dilate(np.isin(reg, np.nonzero(take)[0]).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    return out


def target_outline(rgb, q, light, decided, veto=None, span=None):
    """Design 044 (user 2026-11-18): the target's outline from colour edges around the net's pixels on it.
    Colour regions between thin colour edges (colour_edges); each region's own border, inside the window, weighed by
    the net's equal-prior log-odds of 'moving' (mean):
      taken  > 0, not light (mean calibrated p(light) <= 1/2), not reaching the window's edge, meeting the target's
             pixels: the target's plain faces (a plain mover changes only at its edges)
      still  <= 0 with border pixels in the window (measured): the net's pixels in it are a fringe beyond the target's
             colour edge (a ring around a ball) and are dropped - unless the region holds half or more of the target's
             net pixels: then its colour edge to the target has a gap (a red ball against a dark red wall, one
             region), mixed: unknown, kept
    rgb uint8 (h, w, 3) - the window; q p(moving) at equal priors, light calibrated p(light) (h, w); decided bool.
    -> bool (h, w): kept net pixels and taken regions, 1 px beyond them (over the thin edge)."""
    edge = colour_edges(rgb)
    m, reg = cv2.connectedComponents((~edge).astype(np.uint8), connectivity=4)
    lo = np.log(np.clip(q, 1e-4, 1 - 1e-4) / np.clip(1 - q, 1e-4, 1))
    pr = np.pad(reg, 1, mode="edge")
    border = (reg > 0) & ((pr[:-2, 1:-1] != reg) | (pr[2:, 1:-1] != reg) | (pr[1:-1, :-2] != reg) | (pr[1:-1, 2:] != reg))
    cnt = np.bincount(reg[border], minlength=m).astype(float)
    mean_lo = np.bincount(reg[border], lo[border], m) / np.maximum(cnt, 1)
    size = np.bincount(reg.ravel(), minlength=m)
    lt = np.bincount(reg.ravel(), light.ravel(), m) / np.maximum(size, 1)
    touch = np.zeros(m, bool)
    for e in (reg[0, :], reg[-1, :], reg[:, 0], reg[:, -1]):
        touch[np.unique(e)] = True
    meet = np.zeros(m, bool)
    meet[np.unique(reg[decided])] = True
    taken = (mean_lo > 0) & (lt <= 0.5) & ~touch & (cnt > 0) & meet
    taken[0] = False
    if span is not None:
        # (user 2026-11-18, one object: a region newly touching the target joins only once seen moving with it) a
        # region is taken only when half or more of it lies where the target is: between its own net pixels (the box
        # they span - a plain face moves only at its edges, which surround it) or in the target carried from before
        inside = np.bincount(reg.ravel(), span.ravel().astype(float), m) / np.maximum(size, 1)
        taken &= inside >= 0.5
    if veto is not None:
        # (user 2026-11-18, one object: adjacent regions moving differently are two) a region whose own points move
        # otherwise than the target is another object: its border's motion was the target's edge beside it
        for k in np.nonzero(taken)[0]:
            if veto(reg == k):
                taken[k] = False
    share = np.bincount(reg[decided], minlength=m) / max(int(decided.sum()), 1)
    still = (mean_lo <= 0) & (cnt > 0) & ~taken & (share < 0.5)
    still[0] = False
    tk = np.isin(reg, np.nonzero(taken)[0])
    st = np.isin(reg, np.nonzero(still)[0])
    k3 = np.ones((3, 3), np.uint8)
    add = decided | (cv2.dilate(tk.astype(np.uint8), k3) > 0)
    core = (decided & ~st & ~edge) | tk
    return (cv2.dilate(core.astype(np.uint8), k3) > 0) & add & ~st
