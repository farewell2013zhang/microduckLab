"""EVALUATION ONLY: where each edge in a frame comes from, from the renderer's switches.

An edge pixel (found in the noisy frame) is sorted by comparing its two sides (SIDE px either way along
the gradient) in renders of the same frame:
  noise      the noise-free render shows no edge here (excluded from scoring)
  shadow     turning shadows off takes away more than half of its contrast
  reflection turning the mirror image off does
  highlight  turning highlights off does
  occlusion  the depth jumps across it
  between    the material picture has an edge here and the two sides are different objects
  texture    the material picture has an edge here, one object on both sides (stripes, checks, dots)
  shading    none of these: the surface turns (a box's faces, a ball's curve)
An edge can be several at once. Light: shadow, reflection, highlight, shading. Boundary: occlusion,
between, texture. Scores are compared pairwise: is a light edge of one kind scored as light more than
a boundary of one kind (AUC), using only edges that are purely that kind of light or of boundary.
"""

from __future__ import annotations

import cv2
import numpy as np

import light_edge_teacher as LT
import train_light as TL

LEVEL = 6.0  # grey levels: an edge in a noise-free picture
LIGHT = ("shadow", "reflection", "highlight", "shading")
BOUNDARY = ("occlusion", "between", "texture")


def prepare(path: str) -> dict:
    c = TL.prepare(path)
    z = np.load(path)
    h, w = c["img"].shape[1:3]
    small = lambda a: np.stack([cv2.resize(f, (w, h), interpolation=cv2.INTER_AREA) for f in a])
    for key in ("rgb", "no_shadow", "no_reflection", "no_highlight"):
        c[key] = small(z[key])
    return c


def contrast(img: np.ndarray, xs, ys, n) -> np.ndarray:
    s = LT.soft(img)
    a = LT.sample(s, xs - LT.SIDE * n[:, 0], ys - LT.SIDE * n[:, 1])
    b = LT.sample(s, xs + LT.SIDE * n[:, 0], ys + LT.SIDE * n[:, 1])
    return np.abs(a - b).max(axis=1)


def kinds(c: dict, t: int, ys, xs, n) -> dict[str, np.ndarray]:
    x, y = xs.astype(np.float64), ys.astype(np.float64)
    clean = contrast(c["rgb"][t], x, y, n)
    out = {"noise": clean < LEVEL}
    for key, name in (("no_shadow", "shadow"), ("no_reflection", "reflection"), ("no_highlight", "highlight")):
        out[name] = ~out["noise"] & (clean - contrast(c[key][t], x, y, n) > 0.5 * clean)
    out["occlusion"] = LT.depth_jump(c["depth"][t].astype(np.float32), x, y, n)
    material = contrast(c["albedo"][t], x, y, n) > LEVEL
    seg = c["seg"][t].astype(np.float32)
    ia, ib = LT.sample(seg, x - LT.SIDE * n[:, 0], y - LT.SIDE * n[:, 1]), LT.sample(seg, x + LT.SIDE * n[:, 0], y + LT.SIDE * n[:, 1])
    one = (ia == ib) & (ia == np.round(ia))  # bilinear between two ids is not an id: different objects
    out["between"] = material & ~one
    out["texture"] = material & one
    out["shading"] = ~out["noise"] & ~material & ~out["occlusion"] & ~out["shadow"] & ~out["reflection"] & ~out["highlight"]
    out["mover"] = np.isin(np.round(ia), c["movers"]) | np.isin(np.round(ib), c["movers"])
    return out


def table(score: np.ndarray, k: dict[str, np.ndarray]) -> str:
    """AUC for each pure light kind against each pure boundary kind (0.5: no better than guessing)."""
    keep = ~k["noise"]
    light_any = np.zeros_like(keep)
    bound_any = np.zeros_like(keep)
    for name in LIGHT:
        light_any |= k[name]
    for name in BOUNDARY:
        bound_any |= k[name]
    lines = ["            " + "".join(f"{b:>12s}" for b in BOUNDARY) + "   n light"]
    for a in LIGHT:
        pure_a = keep & k[a] & ~bound_any & (sum(k[o].astype(int) for o in LIGHT) == 1)
        row = f"{a:>12s}"
        for b in BOUNDARY:
            pure_b = keep & k[b] & ~light_any & (sum(k[o].astype(int) for o in BOUNDARY) == 1)
            row += f"{TL.auc(np.r_[score[pure_a], score[pure_b]], np.r_[np.ones(pure_a.sum(), bool), np.zeros(pure_b.sum(), bool)]):12.3f}"
        lines.append(row + f"   {int(pure_a.sum()):7d}")
    counts = "  n boundary: " + ", ".join(
        f"{b} {int((keep & k[b] & ~light_any & (sum(k[o].astype(int) for o in BOUNDARY) == 1)).sum())}" for b in BOUNDARY
    )
    return "\n".join(lines) + "\n" + counts + f"  | noise edges excluded {int(k['noise'].sum())}"
