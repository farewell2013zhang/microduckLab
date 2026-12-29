"""Thin lines as colour edges (user 2026-11-13/14, design 039 regions8.line_test; for design 044's colour_edges):
a 1 px line whose two sides are nearly one colour - an arm's dark rim on a torso of the same colour, a crease
between two legs - is an edge although the two sides show no step. Canny marks a strong such line on both flanks,
a faint one (each flank carries about half its contrast) can stay below its level.

Test, per pixel and per channel: the pixel's colour against the mean of its two neighbours 1 px away, along 4
directions (across a vertical, horizontal or diagonal line): r = c0 - (c(-d) + c(+d)) / 2. Under noise alone
(per-pixel variance s2) r has variance 1.5 s2; the unit (1.5 s2 per channel) from the window itself, on every 4th
pixel across vertical lines (median of r^2 / chi2(0.5, 1): a window is mostly not lines; the noise is the same in
every direction). Over 3 channels: chi2(3); the largest of 4 directions: level at ALPHA / 4 (Bonferroni). Only where
the two neighbours themselves agree (no step between them, same level): a line, not a step's edge (Canny marks that
thin already). A line, not a lone pixel: a passing pixel needs a passing neighbour along the line (noise alone
passes in pairs with chance ~ALPHA^2). Whole arrays shifted, no per-pixel loop.
"""
from __future__ import annotations

import numpy as np

import motion_evidence as ME

# (across, along): across a vertical, a horizontal and the two diagonal lines; along the line itself
_DIRS = (((0, 1), (1, 0)), ((1, 0), (0, 1)), ((1, 1), (1, -1)), ((1, -1), (1, 1)))
_LEVEL = None


def _shift(p, dy, dx, h, w):
    return p[2 + dy:2 + dy + h, 2 + dx:2 + dx + w]


def thin_lines(rgb):
    """rgb uint8 (h, w, 3) -> bool (h, w): pixels standing out from both neighbours along some direction."""
    global _LEVEL
    if _LEVEL is None:
        _LEVEL = (ME.chi2_level(ME.ALPHA / len(_DIRS), 3), ME.chi2_level(0.5, 1))
    level, med1 = _LEVEL
    f = rgb.astype(np.float32)
    h, w = f.shape[:2]
    p = np.pad(f, ((2, 2), (2, 2), (0, 0)), mode="edge")
    c0 = _shift(p, 0, 0, h, w)
    r = c0[::4, ::4] - (_shift(p, 0, -1, h, w)[::4, ::4] + _shift(p, 0, 1, h, w)[::4, ::4]) * 0.5
    inv = 1.0 / np.maximum(np.median((r * r).reshape(-1, 3), axis=0) / med1, 1e-3)
    out = np.zeros((h, w), bool)
    pq = np.pad(np.zeros((h, w), bool), 1)
    for (dy, dx), (ly, lx) in _DIRS:
        a, b = _shift(p, -dy, -dx, h, w), _shift(p, dy, dx, h, w)
        d = c0 - (a + b) * 0.5
        s = a - b
        ok = ((d * d) @ inv > level) & ((s * s) @ inv * 0.75 <= level)
        pq[1:-1, 1:-1] = ok
        out |= ok & (pq[1 + ly:1 + ly + h, 1 + lx:1 + lx + w] | pq[1 - ly:1 - ly + h, 1 - lx:1 - lx + w])
    return out
