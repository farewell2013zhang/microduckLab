"""Moving objects from two frames: closed regions, paired, judged on everything at once.

A region enclosed by edges that has a partner in the last frame, looks like it in colour, texture,
size and shape, has really gone somewhere once the camera is taken out, and leaves behind it what a
background would look like. No clue is a gate; they are weighed together on the same region.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from tracker import FLAGS, hue_likeness


@dataclass
class Patch:
    u: float
    v: float
    area: float
    box: tuple[int, int, int, int]
    mask: np.ndarray  # bool, inside box
    lab: np.ndarray  # mean Lab
    aspect: float
    pixels: np.ndarray  # grey, inside box


def edge_map(rgb: np.ndarray) -> np.ndarray:
    soft = cv2.GaussianBlur(rgb, (5, 5), 0)
    return np.max([cv2.Canny(soft[..., c], 25, 70) for c in range(3)], axis=0)


def closed_regions(rgb: np.ndarray, min_area: int = 120, max_share: float = 0.25) -> list[Patch]:
    grey = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    edges = cv2.dilate(edge_map(rgb), np.ones((3, 3), np.uint8))
    count, labels, stats, centroids = cv2.connectedComponentsWithStats((edges == 0).astype(np.uint8), connectivity=4)
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    h, w = grey.shape
    found = []
    for i in range(1, count):
        x, y, bw, bh, area = stats[i]
        if area < min_area or area > max_share * (FULL_AREA if FULL_AREA is not None else h * w):
            continue
        mask = labels[y : y + bh, x : x + bw] == i
        grown = cv2.dilate(mask.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0  # back over the edge
        found.append(
            Patch(float(centroids[i][0]), float(centroids[i][1]), float(area), (x, y, bw, bh), grown, lab[y : y + bh, x : x + bw][mask].mean(axis=0), bw / bh, grey[y : y + bh, x : x + bw])
        )
    return found


def texture(a: Patch, b: Patch) -> float:
    size = (max(a.box[2], b.box[2]), max(a.box[3], b.box[3]))
    fa, fb = cv2.resize(a.pixels, size).astype(np.float32), cv2.resize(b.pixels, size).astype(np.float32)
    keep = cv2.resize(a.mask.astype(np.uint8), size, interpolation=cv2.INTER_NEAREST) > 0
    fa, fb = fa[keep], fb[keep]
    if len(fa) < 10 or fa.std() < 2 or fb.std() < 2:
        return 0.5  # flat: says nothing either way
    return float(np.clip(np.corrcoef(fa, fb)[0, 1], 0, 1))


def overlap(a: Patch, b: Patch) -> float:
    pa = cv2.resize(a.mask.astype(np.uint8), (32, 32), interpolation=cv2.INTER_NEAREST).astype(bool)
    pb = cv2.resize(b.mask.astype(np.uint8), (32, 32), interpolation=cv2.INTER_NEAREST).astype(bool)
    return float((pa & pb).sum() / max(1, (pa | pb).sum()))


def pair_score(new: Patch, old: Patch) -> dict:
    colour = 0.8 * hue_likeness(new.lab[1:], old.lab[1:]) + 0.2 * float(np.exp(-(((new.lab[0] - old.lab[0]) / 40) ** 2)))
    size = float(np.exp(-((np.log(new.area / old.area) / 0.35) ** 2)))
    shape = 0.5 * overlap(new, old) + 0.5 * float(np.exp(-((np.log(new.aspect / old.aspect) / 0.35) ** 2)))
    tex = texture(new, old)
    return {"colour": colour, "size": size, "shape": shape, "texture": tex, "all": float(colour**0.35 * size**0.3 * shape**0.25 * tex**0.1)}


def uncovered_is_background(new: Patch, old: Patch, H, frame_now: np.ndarray, background: np.ndarray | None) -> float:
    """What the object left behind should now be what was there before: not more of the same."""
    x, y, w, h = old.box
    u, v = cv2.perspectiveTransform(np.float32([[[old.u, old.v]]]), H)[0, 0]
    dx, dy = int(u - old.u), int(v - old.v)
    H_img, W_img = frame_now.shape[:2]
    behind = np.zeros((H_img, W_img), bool)
    ys, xs = np.nonzero(old.mask)
    ys, xs = np.clip(ys + y + dy, 0, H_img - 1), np.clip(xs + x + dx, 0, W_img - 1)
    behind[ys, xs] = True
    nx, ny, nw, nh = new.box
    here = np.zeros((H_img, W_img), bool)
    here[ny : ny + nh, nx : nx + nw] = new.mask
    behind &= ~cv2.dilate(here.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
    if behind.sum() < 15:
        return 0.5  # it barely left anything: no opinion
    left = frame_now[behind].astype(np.float32).mean(axis=0)
    shows = cv2.cvtColor(np.uint8([[left]]), cv2.COLOR_RGB2LAB)[0, 0].astype(np.float32)
    return float(1.0 - 0.7 * hue_likeness(shows[1:], new.lab[1:]) * np.exp(-(((shows[0] - new.lab[0]) / 30) ** 2)))


def merged(a: Patch, b: Patch, shape: tuple[int, int]) -> Patch:
    full = np.zeros(shape, bool)
    for p in (a, b):
        x, y, w, h = p.box
        full[y : y + h, x : x + w] |= p.mask
    ys, xs = np.nonzero(full)
    x0, x1, y0, y1 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
    box = (int(x0), int(y0), int(x1 - x0), int(y1 - y0))
    area = a.area + b.area
    lab = (a.lab * a.area + b.lab * b.area) / area
    pixels = np.zeros((y1 - y0, x1 - x0), np.uint8)
    return Patch(float(xs.mean()), float(ys.mean()), area, box, full[y0:y1, x0:x1], lab, (x1 - x0) / (y1 - y0), pixels)


def touching(a: Patch, b: Patch, shape: tuple[int, int], gap: int = 5) -> bool:
    """Their outlines really meet, not merely their boxes: a shadow below a thing does not."""
    ax, ay, aw, ah = a.box
    bx, by, bw, bh = b.box
    if not (ax - gap < bx + bw and bx - gap < ax + aw and ay - gap < by + bh and by - gap < ay + ah):
        return False
    first = np.zeros(shape, np.uint8)
    second = np.zeros(shape, np.uint8)
    first[ay : ay + ah, ax : ax + aw] = a.mask
    second[by : by + bh, bx : bx + bw] = b.mask
    grown = cv2.dilate(first, np.ones((gap, gap), np.uint8))
    return int((grown & second).sum()) >= 6


def rim_moved(patch: Patch, edges_then: np.ndarray) -> float:
    """How much of its outline was not there last frame. A still box in the path of something
    keeps most of its edges; a thing that moves leaves none of its own behind."""
    x, y, w, h = patch.box
    full = np.zeros(edges_then.shape, np.uint8)
    full[y : y + h, x : x + w] = patch.mask
    rim = (full - cv2.erode(full, np.ones((5, 5), np.uint8))) > 0
    return float(1.0 - (edges_then[rim] > 0).mean()) if rim.any() else 0.0


def moving_regions(old_patches, new_patches, H, frame_now, objects=None, frame_then=None, need=0.6, min_move=2.0, camera=None, memory=None, floor=None) -> list[dict]:
    """Everything weighed on the same region. `objects` is the network's first division."""
    edges_then = None
    if frame_then is not None:
        h_img, w_img = frame_now.shape[:2]
        aligned = cv2.warpPerspective(edge_map(frame_then), H, (w_img, h_img))
        edges_then = cv2.dilate(aligned, np.ones((5, 5), np.uint8))  # two pixels of alignment error
    cache: dict = {}
    pairs = []
    if ROI_WINDOW is not None:
        x0_, x1_, y0_, y1_ = ROI_WINDOW
        new_patches = [p for p in new_patches if p.box[0] < x1_ and p.box[0] + p.box[2] > x0_ and p.box[1] < y1_ and p.box[1] + p.box[3] > y0_]
    for new in new_patches:
        best = None
        for old in old_patches:
            u, v = cv2.perspectiveTransform(np.float32([[[old.u, old.v]]]), H)[0, 0]
            flow = np.array([new.u - u, new.v - v])
            if np.hypot(*flow) > 90:
                continue
            s = pair_score(new, old)
            if best is None or s["all"] > best["all"]:
                best = {**s, "flow": flow, "old": old, "new": new}
        if best is not None:
            pairs.append(best)
    if "layers" in FLAGS and frame_then is not None:
        # the pairings only offer guesses of each piece's shift: a frame where the old outlines pair with
        # nothing (plain_crossing f16-22: a ball on a plain floor) still has its pieces to measure
        return layer_regions(pairs, H, frame_now, frame_then, objects, cache, camera, memory, floor)
    if not pairs:
        return []
    results = []
    for p in pairs:
        n = p["new"]
        # 036h: coming nearer moves the outline outwards without moving its centre. The camera's own
        # share of the growth is taken out with H's local area change; what is left, as how far the
        # outline moved outwards (px), counts as motion just as a shift does (negative: going away).
        o = p["old"]
        c = np.float32([[[o.u, o.v]], [[o.u + 1, o.v]], [[o.u, o.v + 1]]])
        q = cv2.perspectiveTransform(c, H)[:, 0]
        grow = abs(float(np.linalg.det(np.stack([q[1] - q[0], q[2] - q[0]], 1))))  # area factor of H here
        expected = max(o.area * grow, 1.0)
        p["loom"] = float((np.sqrt(n.area / expected) - 1.0) * np.sqrt(n.area / np.pi))
        p["move"] = float(np.hypot(np.hypot(*p["flow"]), p["loom"]))  # the camera is already taken out: static is near 0
        moved = 1.0 - float(np.exp(-((p["move"] / min_move) ** 2)))
        p["left"] = uncovered_is_background(n, p["old"], H, frame_now, None)
        thing = 1.0
        if objects is not None:
            x, y, w, h = n.box
            thing = float(objects[y : y + h, x : x + w][n.mask].mean())
        p["object"] = thing
        if "pieces2" in FLAGS and frame_then is not None:
            p["rim"], p["shift"] = moved_votes(n, np.asarray(p["flow"], float), H, frame_now, frame_then, cache)
        else:
            p["rim"] = 1.0 if edges_then is None else rim_moved(n, edges_then)
        # A motion is only as good as the pairing it came from: a bad match means nothing moved.
        p["total"] = float(
            max(p["all"], 1e-3) ** 0.35 * max(moved, 1e-3) ** 0.15 * p["left"] ** 0.05 * max(thing, 1e-3) ** 0.15 * max(p["rim"], 1e-3) ** 0.3
        )
        if p["total"] >= need:
            results.append(p)
    if "pieces2" in FLAGS and frame_then is not None:
        results = sorted(results, key=lambda r: -r["total"])
        for r in results:
            before = r["new"]
            join_by_motion(r, H, frame_now, frame_then, objects, cache)
            if r["new"] is not before and edges_then is not None:
                r["rim"] = rim_moved(r["new"], edges_then)  # of the whole outline, not the first piece's
        kept = []
        for r in results:  # mostly one inside the other: one thing found twice, each by its own motion test
            same = next((k for k in kept if max(_inside(r["new"], k["new"]), _inside(k["new"], r["new"])) > 0.5 and _agree(r, k, H, frame_now, frame_then, cache)), None)
            if same is None:
                kept.append(r)
                continue
            full = np.zeros(frame_now.shape[:2], bool)
            for q in (same["new"], r["new"]):
                x, y, w, h = q.box
                full[y : y + h, x : x + w] |= q.mask
            same["new"] = as_patch(full, frame_now)  # (walker f42: the whole face was found, then dropped)
            if objects is not None:
                same["object"] = float(objects[full].mean())
        return kept
    # A highlight or the corner of a box makes edges inside one object. Parts that really touch
    # and belong to an object are one thing with it, if they moved alike or their motion cannot be
    # read at all. A shadow is not part of it: the network does not call it an object.
    shape = frame_now.shape[:2]
    for r in results:
        for p in pairs:
            if p is r or p["new"].area >= 3 * r["new"].area or p.get("object", 0.0) < 0.5:
                continue
            if not touching(r["new"], p["new"], shape):
                continue
            alike = np.hypot(*(p["flow"] - r["flow"])) <= max(3.0, 0.35 * np.hypot(*r["flow"]))
            unread = p["all"] < 0.5  # its own pairing failed: its motion says nothing either way
            if (alike and p["move"] >= 0.5 * r["move"]) or unread:
                r["new"] = merged(r["new"], p["new"], shape)
    return sorted(results, key=lambda r: -r["total"])


# ---- 037 (flag pieces2): pieces joined by what two frames' pixels say, not by touching and centroids ----
MIN_AREA = 120  # closed_regions' smallest region: a seed of the partition
DEBUG = None  # a list to collect every join test into (evaluation and calibration only)


def noise_edges(soft: np.ndarray) -> np.ndarray:
    """Edge candidates by the noise. Per channel, the gradient (Sobel) of noise alone is a 2-D Gaussian,
    its size Rayleigh-distributed with median 1.177 s; most pixels of a window are flat, so the median
    size gives s (texture can only raise it: fewer edges, never more). Strong: noise alone that strong
    with chance ALPHA; weaker ones join when they continue a strong one with chance one half (Canny's
    hysteresis: many pixels decide together)."""
    import motion_evidence as ME

    out = np.zeros(soft.shape[:2], np.uint8)
    for c in range(3):
        ch = np.ascontiguousarray(soft[..., c]).astype(np.float32)
        mag = cv2.magnitude(cv2.Sobel(ch, cv2.CV_32F, 1, 0), cv2.Sobel(ch, cv2.CV_32F, 0, 1))
        sg = max(float(np.median(mag)) / np.sqrt(2.0 * np.log(2.0)), 0.5)
        hi, lo = sg * np.sqrt(-2.0 * np.log(ME.ALPHA)), sg * np.sqrt(-2.0 * np.log(0.5))
        out |= cv2.Canny(np.clip(ch, 0, 255).astype(np.uint8), lo, hi, L2gradient=True)
    return out


MIN_TEST = 8  # pixels: the fewest a join test reads


def partition(rgb: np.ndarray, edges: np.ndarray | None = None, min_area: int = MIN_AREA) -> np.ndarray:
    """Every pixel to a piece: the regions enclosed by edges grow over the edges and over the bits too
    small to be regions until they meet (watershed); -1 where they meet."""
    free = cv2.dilate(edge_map(rgb) if edges is None else edges, np.ones((3, 3), np.uint8)) == 0
    count, labels, stats, _ = cv2.connectedComponentsWithStats(free.astype(np.uint8), connectivity=4)
    markers = np.where(stats[labels, cv2.CC_STAT_AREA] >= min_area, labels, 0).astype(np.int32)
    markers[~free] = 0
    cv2.watershed(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), markers)
    return markers


def _residual(now: np.ndarray, then: np.ndarray, valid: np.ndarray, ys: np.ndarray, xs: np.ndarray, d) -> np.ndarray:
    """Squared colour difference (summed over channels) at these pixels if they came from `d` px away;
    NaN where the earlier frame did not see them."""
    mx, my = (xs - d[0]).astype(np.float32), (ys - d[1]).astype(np.float32)
    step = 30000  # remap takes at most 32767 points at a time
    was = np.concatenate([cv2.remap(then, mx[None, i : i + step], my[None, i : i + step], cv2.INTER_LINEAR)[0] for i in range(0, len(mx), step)] or [np.zeros((0, 3), np.float32)])
    ok = np.concatenate([cv2.remap(valid, mx[None, i : i + step], my[None, i : i + step], cv2.INTER_NEAREST)[0] for i in range(0, len(mx), step)] or [np.zeros(0, np.uint8)]) > 0
    r = ((now[ys, xs] - was) ** 2).sum(axis=-1)
    r[~ok] = np.nan
    return r


def _best_shift(now: np.ndarray, then: np.ndarray, mask: np.ndarray, x0: int, y0: int, guess, reach: int):
    """Where these pixels (mask, its corner at x0, y0) came from: the best whole-pixel shift by masked
    template matching around `guess`, refined to a fraction of a pixel by a parabola each way."""
    h, w = mask.shape
    H_img, W_img = then.shape[:2]
    gx, gy = int(round(guess[0])), int(round(guess[1]))
    ax, ay = x0 - gx - reach, y0 - gy - reach
    bx, by = ax + w + 2 * reach, ay + h + 2 * reach
    if ax < 0 or ay < 0 or bx > W_img or by > H_img or mask.sum() < 8:
        return None
    templ = now[y0 : y0 + h, x0 : x0 + w]
    m = np.repeat(mask.astype(np.float32)[..., None], 3, axis=2)
    cost = cv2.matchTemplate(then[ay:by, ax:bx], templ, cv2.TM_SQDIFF, mask=m)
    j, i = np.unravel_index(int(np.argmin(cost)), cost.shape)
    frac = []
    for c in ((cost[j, i - 1], cost[j, i], cost[j, i + 1]) if 0 < i < cost.shape[1] - 1 else None, (cost[j - 1, i], cost[j, i], cost[j + 1, i]) if 0 < j < cost.shape[0] - 1 else None):
        if c is None:
            frac.append(0.0)
            continue
        den = c[0] - 2 * c[1] + c[2]
        frac.append(float(np.clip(0.5 * (c[0] - c[2]) / den, -0.5, 0.5)) if den > 0 else 0.0)
    # template placed at (ax + i, ay + j) in the earlier frame: it came from there
    return np.array([x0 - (ax + i + frac[0]), y0 - (ay + j + frac[1])])


UNIT_OVERRIDE = None  # (flag roi) the whole picture's noise unit, when only a window is looked at
STILL_OVERRIDE = None  # (flag roi) the whole picture's still majority (centre, sd), when only a window is looked at
LAST_STILL = None  # the still majority (centre, sd) of the last whole-picture layer_regions
FULL_AREA = None  # (flag roi) the whole picture's area when only a window is looked at: "big" (a quarter of the picture) keeps its meaning
ROI_WINDOW = None  # (flag roi v3) (x0, x1, y0, y1): only the pieces meeting this window are measured; the rest as before


def _frames(H, frame_now, frame_then, cache: dict):
    """Blurred now, blurred earlier frame carried by the camera, where it saw, and the noise level of
    one pixel's residual (the still majority explains itself by staying put), once per frame."""
    if "soft_now" not in cache:
        import motion_evidence as ME

        h_img, w_img = frame_now.shape[:2]
        cache["soft_now"] = cv2.GaussianBlur(frame_now, (5, 5), 0).astype(np.float32)
        cache["soft_then"] = cv2.warpPerspective(cv2.GaussianBlur(frame_then, (5, 5), 0), H, (w_img, h_img)).astype(np.float32)
        valid = cv2.warpPerspective(np.ones((h_img, w_img), np.uint8), H, (w_img, h_img), flags=cv2.INTER_NEAREST)
        cache["valid"] = cv2.erode(valid, np.ones((5, 5), np.uint8))
        wy, wx = np.nonzero(cache["valid"][::4, ::4] > 0)
        r0 = _residual(cache["soft_now"], cache["soft_then"], cache["valid"], wy * 4, wx * 4, (0.0, 0.0))
        r0 = r0[np.isfinite(r0)]
        unit = float(np.median(r0)) / 2.366 if len(r0) > 50 else 4.0  # median of chi-squared with 3 dof
        if UNIT_OVERRIDE is not None:
            unit = UNIT_OVERRIDE  # a window: its still majority is not the picture's (the target fills much of it)
        cache["unit"] = max(unit, 0.1)
        cache["level"] = max(unit, 0.1) * ME.chi2_level(ME.ALPHA, 3)
    return cache["soft_now"], cache["soft_then"], cache["valid"], cache["level"]


def moved_votes(patch: Patch, flow: np.ndarray, H, frame_now, frame_then, cache: dict) -> tuple[float, np.ndarray]:
    """pieces2's replacement for rim_moved: of the region's pixels (its outline included) where staying
    put and its own motion differ by more than noise, the share its own motion explains better. Each
    is compared where it would be under each, not with whatever edge happens to lie near. Also the
    motion it measured (its pixels matched, not its centroid: an outline that grows moves the centroid)."""
    soft_now, soft_then, valid, level = _frames(H, frame_now, frame_then, cache)
    x, y, w, h = patch.box
    h_img, w_img = frame_now.shape[:2]
    full = np.zeros((h_img, w_img), np.uint8)
    full[y : y + h, x : x + w] = patch.mask
    outlined = cv2.dilate(full, np.ones((5, 5), np.uint8)) > 0
    ys, xs = np.nonzero(outlined)
    reach = int(8 + 0.5 * np.hypot(*flow))
    d = _best_shift(soft_now, soft_then, outlined[ys.min() : ys.max() + 1, xs.min() : xs.max() + 1], int(xs.min()), int(ys.min()), flow, reach)
    if d is None:
        d = flow
    r_mov = _residual(soft_now, soft_then, valid, ys, xs, d)
    r_still = _residual(soft_now, soft_then, valid, ys, xs, (0.0, 0.0))
    ok = np.isfinite(r_mov) & np.isfinite(r_still)
    if "owned" in FLAGS:
        ok &= _owned(full > 0, outlined, d, soft_now, soft_then, valid, level)[ys, xs]
    share, m = _votes(r_mov[ok], r_still[ok], level)
    return (share if m else 0.0), np.asarray(d, float)


def _owned(inside: np.ndarray, outlined: np.ndarray, d, soft_now, soft_then, valid, level: float) -> np.ndarray:
    """(037, flag owned) Which pixels of a region and its outline are its own evidence for moving by d. An edge
    that moves belongs to the side that moves with it: where the pixels just outside the outline also move by d
    (rather than stay put), that stretch of edge is explained by the neighbour as well, and the one in front owns
    it; it is evidence for neither. Where the outside stays put, the moving edge is this region's. (A flat still
    floor strip beside the ball took the ball's motion from the one edge it had, the shared one:
    pulsing_light_circle f142.)"""
    h_img, w_img = inside.shape
    ring = (cv2.dilate(outlined.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0) & ~outlined  # just outside
    ry, rx = np.nonzero(ring)
    vote = np.zeros((h_img, w_img), np.float32)
    seen = np.zeros((h_img, w_img), np.float32)
    if len(ry):
        a = _residual(soft_now, soft_then, valid, ry, rx, d)
        b = _residual(soft_now, soft_then, valid, ry, rx, (0.0, 0.0))
        good = np.isfinite(a) & np.isfinite(b) & (np.abs(np.nan_to_num(a) - np.nan_to_num(b)) > level)
        vote[ry[good], rx[good]] = np.where(a[good] < b[good], 1.0, -1.0)
        seen[ry[good], rx[good]] = 1.0
    k = (9, 9)  # an outline pixel looks at the outside within the reach of its own edge band
    local = cv2.boxFilter(vote, -1, k, normalize=False)
    count = cv2.boxFilter(seen, -1, k, normalize=False)
    shared = (count > 0) & (local > 0)  # the outside here moves with it rather than staying put
    return inside | (outlined & ~shared)


def _votes(a: np.ndarray, b: np.ndarray, level: float) -> tuple[float, int]:
    """Share of pixels that a explains better than b, among those where they differ by more than noise."""
    told = np.abs(a - b) > level
    m = int(told.sum())
    return (float((a[told] < b[told]).mean()) if m else 0.5), m


def join_by_motion(r: dict, H, frame_now: np.ndarray, frame_then: np.ndarray, objects, cache: dict | None = None) -> None:
    """Grow a moving region over the pieces around it that move with it.

    A piece joins when, on its own pixels (its outer edges included, the edge it shares with the region
    left out: that edge belongs to whichever is in front), the region's motion explains it better than
    staying put, and a motion of its own does not explain it better than the region's. Both compare
    residuals on the same pixels, so their contrast cancels; significance from ALPHA and the pixels'
    correlation length. The region's motion is read on the region with its own outline (a smooth inside
    alone fixes no position). Shadows move along too: a piece the network does not call an object does
    not join (as before)."""
    import motion_evidence as ME

    patch = r["new"]
    h_img, w_img = frame_now.shape[:2]
    x, y, w, h = patch.box
    pad = max(w, h) + 10
    N0, M0, N1, M1 = max(0, x - pad), max(0, y - pad), min(w_img, x + w + pad), min(h_img, y + h + pad)  # its surroundings
    soft_now = cv2.GaussianBlur(frame_now, (5, 5), 0).astype(np.float32)
    soft_then = cv2.warpPerspective(cv2.GaussianBlur(frame_then, (5, 5), 0), H, (w_img, h_img)).astype(np.float32)
    valid = cv2.warpPerspective(np.ones((h_img, w_img), np.uint8), H, (w_img, h_img), flags=cv2.INTER_NEAREST)
    valid = cv2.erode(valid, np.ones((5, 5), np.uint8))
    # Fine pieces: every bit enclosed by candidate edges is a piece of its own (too small a seed would
    # let the surroundings flood it); motion decides what joins. One partition of the whole frame, shared
    # by every region: a piece is judged whole (a window around the first piece cut the face in two,
    # walker f42), and the same piece is the same for every region. The noise is the camera's.
    if cache is None or "pieces" not in cache:
        pieces = partition(frame_now, noise_edges(soft_now), MIN_TEST)
        if cache is not None:
            cache["pieces"] = pieces
    else:
        pieces = cache["pieces"]
    if cache is None or "piece_boxes" not in cache:
        found = _piece_boxes(pieces)
        if cache is not None:
            cache["piece_boxes"] = found
    else:
        found = cache["piece_boxes"]
    boxes, areas = found
    X0, Y0, X1, Y1 = 0, 0, w_img, h_img
    lab = pieces
    full = np.zeros((Y1 - Y0, X1 - X0), bool)
    full[y - Y0 : y - Y0 + h, x - X0 : x - X0 + w] = patch.mask
    inside = np.bincount(np.maximum(lab[full], 0), minlength=len(areas))
    ids = [int(a) for a in np.nonzero(inside)[0] if a > 0 and inside[a] >= 0.5 * areas[a]]
    group = np.isin(lab, ids) | full if ids else full
    seam = lambda m: cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8)) > 0  # over the -1 lines
    group = seam(group)
    flow = np.asarray(r["flow"], float)
    reach = int(8 + 0.5 * np.hypot(*flow))
    n_eff = lambda n: max(n / ME.CORR_LEN**2, 1.0)
    z = ME.Z(ME.ALPHA)
    # Noise of one pixel's residual: the still majority of the window explains itself by staying put.
    # A residual of noise alone (3 channels) is below `level` but with chance ALPHA.
    wy, wx = np.nonzero(valid[M0:M1, N0:N1] > 0)
    r0 = _residual(soft_now, soft_then, valid, wy + M0, wx + N0, (0.0, 0.0))
    r0 = r0[np.isfinite(r0)]
    unit = float(np.median(r0)) / 2.366 if len(r0) > 50 else 4.0  # median of chi-squared with 3 dof
    level = max(unit, 0.1) * ME.chi2_level(ME.ALPHA, 3)
    tried, log = set(), []  # tried: pieces that can never join (too big, not an object)
    against = set()  # pieces whose own pixels say they are not part of it: still, or a motion of their own
    while True:  # most certain first: one piece a round, then the region's motion and wake read again
        outlined = cv2.dilate(group.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0  # with its own outline
        ys, xs = np.nonzero(outlined)
        gx0, gy0 = xs.min(), ys.min()
        d = _best_shift(soft_now, soft_then, outlined[gy0 : ys.max() + 1, gx0 : xs.max() + 1], X0 + gx0, Y0 + gy0, flow, reach)
        if d is None:
            break
        ring = outlined
        around = set(np.unique(lab[ring & ~group]).tolist()) - set(ids) - tried - {-1, 0}
        best, best_z = None, -np.inf
        # Left out of every piece's test: the shared edge, and where the region itself was a frame ago (what
        # it uncovered: background that showed the region last frame looks to move with it, whatever it is).
        near_group = cv2.dilate(group.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
        M = np.float32([[1, 0, -d[0]], [0, 1, -d[1]]])
        near_group |= cv2.dilate(cv2.warpAffine(group.astype(np.uint8), M, group.shape[::-1], flags=cv2.INTER_NEAREST), np.ones((7, 7), np.uint8)) > 0
        for q in sorted(around):
            if areas[q] > 0.25 * h_img * w_img:
                tried.add(q)
                continue
            sy, sx = boxes[q - 1]  # the piece's own box, with room for its outer edges
            b0, b1, a0, a1 = max(0, sy.start - 3), min(h_img, sy.stop + 3), max(0, sx.start - 3), min(w_img, sx.stop + 3)
            piece_l = lab[b0:b1, a0:a1] == q
            qy, qx = np.nonzero(piece_l)
            thing = 1.0 if objects is None else float(objects[qy + b0, qx + a0].mean())
            if thing < 0.5:
                tried.add(q)
                against.add(q)
                log.append((q, "not object"))
                continue
            ng = near_group[b0:b1, a0:a1]
            own_l = (cv2.dilate(piece_l.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0) & ~ng  # its own outer edges in, the shared edge out
            if own_l.sum() < MIN_TEST:
                own_l = piece_l & ~ng
            if own_l.sum() < MIN_TEST:
                own_l = piece_l
            oy, ox = np.nonzero(own_l)
            oy, ox = oy + b0, ox + a0
            own = None  # (full-frame mask only when debugging)
            px0, py0 = ox.min(), oy.min()
            res_with = _residual(soft_now, soft_then, valid, oy + Y0, ox + X0, d)
            res_still = _residual(soft_now, soft_then, valid, oy + Y0, ox + X0, (0.0, 0.0))
            d_own = _best_shift(soft_now, soft_then, own_l[py0 - b0 : oy.max() + 1 - b0, px0 - a0 : ox.max() + 1 - a0], X0 + px0, Y0 + py0, d, reach)
            res_own = res_with if d_own is None else _residual(soft_now, soft_then, valid, oy + Y0, ox + X0, d_own)
            ok = np.isfinite(res_with) & np.isfinite(res_still) & np.isfinite(res_own)
            if ok.sum() < MIN_TEST:
                continue
            n = n_eff(int(ok.sum()))
            a_with, a_still, a_own = (max(float(v[ok].mean()), 1e-3) for v in (res_with, res_still, res_own))
            # Each pixel votes for the motion that explains it, if the two differ by more than noise could
            # make them; the share of votes is tested against one half (sign test, effective pixels). A
            # strip that something else uncovered is a few votes, not the whole mean.
            vote_moves, m_moves = _votes(res_with[ok], res_still[ok], level)
            vote_other, m_other = _votes(res_own[ok], res_with[ok], level)
            z1 = ME.Z(2.0 * ME.ALPHA)  # one-sided: is the share above one half
            moves = vote_moves > 0.5 + z1 * 0.5 / np.sqrt(n_eff(m_moves)) if m_moves else False
            same = not (vote_other > 0.5 + z1 * 0.5 / np.sqrt(n_eff(m_other))) if m_other else True
            log.append((q, int(ok.sum()), round(a_still / a_with, 2), round(a_with / a_own, 2), round(vote_moves, 2), m_moves, round(vote_other, 2), m_other, bool(moves), bool(same)))
            if DEBUG is not None:
                DEBUG.append(dict(piece=(X0, Y0, lab == q), group=(X0, Y0, group.copy()), n=float(n), still=a_still / a_with, own=a_with / a_own, flow=np.asarray(d).tolist(),
                                  own_px=(oy[ok] + Y0, ox[ok] + X0), r_with=res_with[ok], r_still=res_still[ok], now=soft_now[Y0:Y1, X0:X1].copy(), then=soft_then[Y0:Y1, X0:X1].copy()))
            z_moves = (vote_moves - 0.5) * 2.0 * np.sqrt(n_eff(m_moves))
            stays = vote_moves < 0.5 - z1 * 0.5 / np.sqrt(n_eff(m_moves)) if m_moves else False
            if stays or not same:
                against.add(q)
            else:
                against.discard(q)  # (read again after the region grew)
            if moves and same and z_moves > best_z:
                best, best_z = q, z_moves
        if best is None:
            break
        group = seam(group | (lab == best))
    r["join_log"] = log
    # What the region wholly encloses is part of it unless shown otherwise (the user's rule, 2026-11-08):
    # bits too small to read and seams join; a piece whose own pixels said it stays put, moves its own way,
    # or is not an object (the network) stays out: a thing in front of it, or background through a gap
    # (pulsing_light_wood f120: the still box behind enclosed the moving target and took it in).
    cs, _ = cv2.findContours(group.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    filled = cv2.drawContours(np.zeros(group.shape, np.uint8), cs, -1, 1, -1) > 0
    if against:
        filled &= ~np.isin(lab, list(against)) | group
    group = filled
    if group.sum() > full.sum():
        out = np.zeros((h_img, w_img), bool)
        out[Y0:Y1, X0:X1] = group
        r["new"] = as_patch(out, frame_now)
        r["joined"] = True  # every added piece passed the motion test: it moves with the first one
        if d is not None:  # what the whole was measured to do, and what the network says of the whole
            r["flow"] = np.asarray(d, float)
            r["shift"] = np.asarray(d, float)
        if objects is not None:
            r["object"] = float(objects[out].mean())


def _agree(a: dict, b: dict, H, frame_now, frame_then, cache: dict) -> bool:
    """Two overlapping regions are one thing found twice if their motions agree: on the pixels of each that
    the other does not cover (the edge between them left out), the other's motion explains them no worse,
    by the same sign test as joining. Overlap alone is not enough (a still box can enclose the target in
    front of it)."""
    import motion_evidence as ME

    soft_now, soft_then, valid, level = _frames(H, frame_now, frame_then, cache)
    shape = frame_now.shape[:2]
    masks = []
    for r in (a, b):
        m = np.zeros(shape, bool)
        x, y, w, h = r["new"].box
        m[y : y + h, x : x + w] = r["new"].mask
        masks.append(m)
    shifts = [np.asarray(r.get("shift", r["flow"]), float) for r in (a, b)]
    z1 = ME.Z(2.0 * ME.ALPHA)
    for i in (0, 1):
        own, other = masks[i], masks[1 - i]
        only = own & ~(cv2.dilate(other.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0)
        if only.sum() < MIN_TEST:
            continue
        ys, xs = np.nonzero(only)
        r_own = _residual(soft_now, soft_then, valid, ys, xs, shifts[i])
        r_other = _residual(soft_now, soft_then, valid, ys, xs, shifts[1 - i])
        ok = np.isfinite(r_own) & np.isfinite(r_other)
        share, m = _votes(r_own[ok], r_other[ok], level)
        if m and share > 0.5 + z1 * 0.5 / np.sqrt(max(m / ME.CORR_LEN**2, 1.0)):
            return False
    return True


def _piece_boxes(lab: np.ndarray):
    """Per label (1..max): its box as (row slice, column slice), and every label's area."""
    k = int(lab.max()) + 1
    ys, xs = np.nonzero(lab > 0)
    q = lab[ys, xs]
    y0, x0 = np.full(k, 1 << 30), np.full(k, 1 << 30)
    y1, x1 = np.full(k, -1), np.full(k, -1)
    np.minimum.at(y0, q, ys); np.minimum.at(x0, q, xs)
    np.maximum.at(y1, q, ys); np.maximum.at(x1, q, xs)
    boxes = [(slice(int(y0[i]), int(y1[i]) + 1), slice(int(x0[i]), int(x1[i]) + 1)) if y1[i] >= 0 else (slice(0, 0), slice(0, 0)) for i in range(1, k)]
    return boxes, np.bincount(q, minlength=k)


def as_patch(mask: np.ndarray, rgb: np.ndarray) -> Patch:
    ys, xs = np.nonzero(mask)
    x0, x1, y0, y1 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)[mask].mean(axis=0)
    grey = cv2.cvtColor(rgb[y0:y1, x0:x1], cv2.COLOR_RGB2GRAY)
    return Patch(float(xs.mean()), float(ys.mean()), float(mask.sum()), (int(x0), int(y0), int(x1 - x0), int(y1 - y0)), mask[y0:y1, x0:x1], lab, (x1 - x0) / (y1 - y0), grey)


def _inside(a: Patch, b: Patch) -> float:
    """Share of a that lies in b."""
    ax, ay, aw, ah = a.box
    bx, by, bw, bh = b.box
    x0, y0, x1, y1 = min(ax, bx), min(ay, by), max(ax + aw, bx + bw), max(ay + ah, by + bh)
    ma, mb = np.zeros((y1 - y0, x1 - x0), bool), np.zeros((y1 - y0, x1 - x0), bool)
    ma[ay - y0 : ay - y0 + ah, ax - x0 : ax - x0 + aw] = a.mask
    mb[by - y0 : by - y0 + bh, bx - x0 : bx - x0 + bw] = b.mask
    return float((ma & mb).sum() / max(1, ma.sum()))


# ---- 037s (flag still2): "still" is not "carried exactly by H". H is the floor's map, made from the fitted
# camera step (R, t), whose error flow parsing states (6x6 covariance), and only a point on the floor
# follows it: a still point at another depth slides along its epipolar line by its parallax. ----
def still_set(camera, H, u: float, v: float, steps: int = 24):
    """At pixel (u, v) of the current frame: the shifts (then->now, beyond H) a still point there can show.
    Points of the segment from infinitely far to as near as anything can be (NEAREST_DEPTH_M; a mirrored
    point lies beyond the floor, so the floor bounds nothing), each with the 2x2 covariance of the
    camera step's error carried to the picture at that depth. None without a camera step."""
    from flow_parsing import rotvec
    from scene_tracker import NEAREST_DEPTH_M

    if camera is None or camera[1] is None or camera[1][3] is None:
        return None
    K, (R, t, cov, (n, h)) = camera[0], camera[1]
    K_inv = np.linalg.inv(K)
    p = np.linalg.inv(H) @ np.array([u, v, 1.0])
    ray = K_inv @ (p / p[2])  # where it was a frame ago, z = 1
    rho_f = float(n @ ray) / max(h, 1e-6)

    def proj(rho, Rm, tm):
        q = K @ (Rm @ ray + rho * tm)
        return q[:2] / q[2]

    base = proj(rho_f, R, t)  # where H puts it
    shifts, covs = [], []
    for rho in np.linspace(0.0, 1.0 / NEAREST_DEPTH_M, steps):
        c = proj(rho, R, t)
        J = np.zeros((2, 6))
        for j in range(6):
            dx = np.zeros(6)
            dx[j] = 1e-6
            J[:, j] = (proj(rho, rotvec(dx[:3]) @ R, t + dx[3:]) - c) / 1e-6
        shifts.append(c - base)
        covs.append(J @ cov @ J.T + 1e-4 * np.eye(2))
    return np.array(shifts), np.array(covs)


def _allowed(sset, dx: np.ndarray, dy: np.ndarray) -> np.ndarray:
    """Which shifts (dx, dy grids) a still point can show: within the chance-ALPHA ellipse of the camera
    step's error around some point of its parallax segment (the segment densified to 0.25 px)."""
    import motion_evidence as ME

    shifts, covs = sset
    pts, cs = [shifts[0]], [covs[0]]
    for k in range(1, len(shifts)):
        m = max(1, int(np.ceil(np.hypot(*(shifts[k] - shifts[k - 1])) / 0.25)))
        for s in np.arange(1, m + 1) / m:
            pts.append((1 - s) * shifts[k - 1] + s * shifts[k])
            cs.append((1 - s) * covs[k - 1] + s * covs[k])
    limit = ME.chi2_level(ME.ALPHA, 2)
    best = np.full(dx.shape, np.inf)
    for p, c in zip(pts, cs):
        ci = np.linalg.inv(c)
        ex, ey = dx - p[0], dy - p[1]
        best = np.minimum(best, ci[0, 0] * ex * ex + 2 * ci[0, 1] * ex * ey + ci[1, 1] * ey * ey)
    return best <= limit


def _still_shift(now, then, mask, x0: int, y0: int, sset):
    """The shift, among those a still point can show (still_set), that explains these pixels best: the
    still hypothesis fitted to them. (0, 0) if there is no camera step or the window leaves the picture."""
    if sset is None:
        return np.zeros(2)
    shifts, covs = sset
    sd = float(np.sqrt(max(np.linalg.eigvalsh(c).max() for c in covs)))
    centre = 0.5 * (shifts.min(axis=0) + shifts.max(axis=0))
    reach = int(np.ceil(0.5 * np.hypot(*(shifts.max(axis=0) - shifts.min(axis=0))) + 3 * sd)) + 2
    h, w = mask.shape
    H_img, W_img = then.shape[:2]
    gx, gy = int(round(centre[0])), int(round(centre[1]))
    ax, ay = x0 - gx - reach, y0 - gy - reach
    if ax < 0 or ay < 0 or ax + w + 2 * reach > W_img or ay + h + 2 * reach > H_img or mask.sum() < 8:
        return np.zeros(2)
    templ = now[y0 : y0 + h, x0 : x0 + w]
    m = np.repeat(mask.astype(np.float32)[..., None], 3, axis=2)
    cost = cv2.matchTemplate(then[ay : ay + h + 2 * reach, ax : ax + w + 2 * reach], templ, cv2.TM_SQDIFF, mask=m)
    jj, ii = np.mgrid[0 : cost.shape[0], 0 : cost.shape[1]]
    dx, dy = (x0 - (ax + ii)).astype(float), (y0 - (ay + jj)).astype(float)
    ok = _allowed(sset, dx, dy)
    if not ok.any():
        return np.zeros(2)
    c = np.where(ok, cost, np.inf)
    j, i = np.unravel_index(int(np.argmin(c)), c.shape)
    best = np.array([dx[j, i], dy[j, i]])
    if "substill" in FLAGS:
        # to a fraction of a pixel, as the piece's own shift is (_best_shift): a still shift held to whole
        # pixels loses to a moving one that is not (walker f145: a still pillar face, its parallax 0.3 px,
        # compared at (1, 0) against its own (0.54, 0.44), voted 655 to 100 that it moved; at (0, 0) 311 to 492)
        frac = []
        for cc in ((cost[j, i - 1], cost[j, i], cost[j, i + 1]) if 0 < i < cost.shape[1] - 1 else None, (cost[j - 1, i], cost[j, i], cost[j + 1, i]) if 0 < j < cost.shape[0] - 1 else None):
            if cc is None:
                frac.append(0.0)
                continue
            den = cc[0] - 2 * cc[1] + cc[2]
            frac.append(float(np.clip(0.5 * (cc[0] - cc[2]) / den, -0.5, 0.5)) if den > 0 else 0.0)
        step = -np.array(frac)  # the template one place further on means a shift one smaller
        for _ in range(5):  # kept among the still shifts: halved back towards the whole pixel if it leaves them
            cand_ = best + step
            if _allowed(sset, np.array([[cand_[0]]]), np.array([[cand_[1]]]))[0, 0]:
                return cand_
            step = step / 2
    return best


def _occlusion(group: np.ndarray, d_g, piece: np.ndarray, d_p, soft_now, soft_then, valid, level: float) -> dict:
    """Is there a strip, along the edge between two parts, that one of them covered or uncovered? Two
    things moving differently hide or show a strip of the one behind: its pixels have no counterpart in
    the other frame, and no motion of either side (nor any between them, as one body turning or
    nearing would show) explains them. Inside one body nothing appears or disappears at the edge.
    Forward: pixels of now near the edge, from the earlier frame; backward: pixels of the earlier frame
    near where the edge was, into now. Returns the share of pixels so unexplained and their count."""
    d_g, d_p = np.asarray(d_g, float), np.asarray(d_p, float)
    gap = float(np.hypot(*(d_p - d_g)))
    ts = np.linspace(0.0, 1.0, max(2, int(np.ceil(gap / 0.5)) + 1))
    k = np.ones((7, 7), np.uint8)
    edge = (cv2.dilate(group.astype(np.uint8), k) > 0) & (cv2.dilate(piece.astype(np.uint8), k) > 0)
    out = {}
    ys, xs = np.nonzero(edge)
    if len(ys) == 0:
        return dict(fwd=(0.0, 0), back=(0.0, 0))
    res = np.stack([_residual(soft_now, soft_then, valid, ys, xs, d_g + t * (d_p - d_g)) for t in ts])
    ok = np.all(np.isfinite(res), axis=0)
    best = res[:, ok].min(axis=0)
    out["fwd"] = (float((best > level).mean()) if ok.any() else 0.0, int(ok.sum()))
    # backward: where the edge was a frame ago (each side carried back by its own motion), widened by the gap
    h_img, w_img = group.shape
    was = np.zeros((h_img, w_img), np.uint8)
    for d in (d_g, d_p):
        M = np.float32([[1, 0, -d[0]], [0, 1, -d[1]]])
        was |= cv2.warpAffine(edge.astype(np.uint8), M, (w_img, h_img), flags=cv2.INTER_NEAREST)
    was = cv2.dilate(was, np.ones((2 * int(np.ceil(gap / 2)) + 1,) * 2, np.uint8)) > 0
    by, bx = np.nonzero(was)
    back = []
    for t in ts:
        d = d_g + t * (d_p - d_g)
        # the earlier frame's pixel at p, found in now at p + d: residual with the roles of the frames swapped
        back.append(_residual(soft_then, soft_now, np.ones_like(valid), by, bx, -d))
    back = np.stack(back)
    vb = valid[by, bx] > 0
    okb = np.all(np.isfinite(back), axis=0) & vb
    bb = back[:, okb].min(axis=0)
    out["back"] = (float((bb > level).mean()) if okb.any() else 0.0, int(okb.sum()))
    return out


# ---- 037L (flag layers): pieces of the whole frame assigned to motion layers together, not region by region ----
def _affine_fit(now, then, valid, ys, xs, d0, iters: int = 6):
    """Affine motion u(x) = a + A (x - c) of these pixels (then -> now), Gauss-Newton from the shift d0 on the
    colour residual. Returns (a, A, c)."""
    c = np.array([xs.mean(), ys.mean()])
    p = np.r_[np.asarray(d0, float), 0.0, 0.0, 0.0, 0.0]  # a_x, a_y, A11, A12, A21, A22
    dx, dy = xs - c[0], ys - c[1]
    gx_t = np.stack([cv2.Sobel(then[..., k], cv2.CV_32F, 1, 0, ksize=3) / 8 for k in range(3)], -1)
    gy_t = np.stack([cv2.Sobel(then[..., k], cv2.CV_32F, 0, 1, ksize=3) / 8 for k in range(3)], -1)
    for _ in range(iters):
        ux = p[0] + p[2] * dx + p[3] * dy
        uy = p[1] + p[4] * dx + p[5] * dy
        mx, my = (xs - ux).astype(np.float32), (ys - uy).astype(np.float32)
        step = 30000
        was = np.concatenate([cv2.remap(then, mx[None, i:i + step], my[None, i:i + step], cv2.INTER_LINEAR)[0] for i in range(0, len(mx), step)])
        gx = np.concatenate([cv2.remap(gx_t, mx[None, i:i + step], my[None, i:i + step], cv2.INTER_LINEAR)[0] for i in range(0, len(mx), step)])
        gy = np.concatenate([cv2.remap(gy_t, mx[None, i:i + step], my[None, i:i + step], cv2.INTER_LINEAR)[0] for i in range(0, len(mx), step)])
        ok = np.concatenate([cv2.remap(valid, mx[None, i:i + step], my[None, i:i + step], cv2.INTER_NEAREST)[0] for i in range(0, len(mx), step)]) > 0
        r = (now[ys, xs] - was)[ok]  # n x 3
        # d(was)/d(u) = -grad then; residual r = now - was, so dr/dp = grad . du/dp
        J = np.stack([gx[ok], gy[ok], gx[ok] * dx[ok, None], gx[ok] * dy[ok, None], gy[ok] * dx[ok, None], gy[ok] * dy[ok, None]], -1)  # n x 3 x 6
        Jm = J.reshape(-1, 6)
        # minimise |r + J dp|^2: dp = -(J^T J)^-1 J^T r
        dp = -np.linalg.solve(Jm.T @ Jm + 1e-6 * np.eye(6), Jm.T @ r.reshape(-1))
        p = p + dp
        if np.abs(dp).max() < 1e-3:
            break
    return p[:2].copy(), np.array([[p[2], p[3]], [p[4], p[5]]]), c


def _affine_residual(now, then, valid, ys, xs, a, A, c):
    ux = a[0] + A[0, 0] * (xs - c[0]) + A[0, 1] * (ys - c[1])
    uy = a[1] + A[1, 0] * (xs - c[0]) + A[1, 1] * (ys - c[1])
    mx, my = (xs - ux).astype(np.float32), (ys - uy).astype(np.float32)
    step = 30000
    was = np.concatenate([cv2.remap(then, mx[None, i:i + step], my[None, i:i + step], cv2.INTER_LINEAR)[0] for i in range(0, len(mx), step)])
    ok = np.concatenate([cv2.remap(valid, mx[None, i:i + step], my[None, i:i + step], cv2.INTER_NEAREST)[0] for i in range(0, len(mx), step)]) > 0
    r = ((now[ys, xs] - was) ** 2).sum(-1)
    r[~ok] = np.nan
    return r


def _shift_cov(now, then, valid, ys, xs, d, unit: float, level: float) -> np.ndarray:
    """How well a piece's shift is known: the inverse curvature of its residual at the shift (Laplace).
    Per pixel the residual is unit * chi-squared(3) under noise alone, so the log-likelihood is
    -sum(r) / (2 unit); neighbouring pixels share their noise (n / CORR_LEN^2 independent ones), and a piece
    its shift does not explain (residual above noise) is known as poorly as it fits. A flat piece has no
    curvature: its shift is not known at all. Residuals are truncated at the noise level (a pixel no shift
    of this piece explains, the rim of a ball passing in front of it, gives no precision)."""
    import motion_evidence as ME

    d = np.asarray(d, float)
    e = 0.5
    offs = [(0, 0), (e, 0), (-e, 0), (0, e), (0, -e), (e, e), (-e, -e), (e, -e), (-e, e)]
    R = np.minimum(np.stack([_residual(now, then, valid, ys, xs, d + np.array(o)) for o in offs]), level)
    ok = np.isfinite(R).all(axis=0)
    m = int(ok.sum())
    if m < MIN_TEST:
        return np.eye(2) * 1e6
    f = R[:, ok].mean(axis=1)
    hxx = (f[1] - 2 * f[0] + f[2]) / e**2
    hyy = (f[3] - 2 * f[0] + f[4]) / e**2
    hxy = (f[5] + f[6] - f[7] - f[8]) / (4 * e**2)
    Hm = np.array([[hxx, hxy], [hxy, hyy]])
    sigma2 = max(unit, f[0] / 3.0)
    info = m * Hm / (2.0 * sigma2) / ME.CORR_LEN**2
    w, V = np.linalg.eigh(info)
    w = np.maximum(w, 1e-6)  # a direction without curvature: unknown
    return (V / w) @ V.T


def _still_spread(D: np.ndarray, C: np.ndarray, n: np.ndarray, iters: int = 4):
    """The still majority's offset and spread (the frame's own error of H), per axis, from shifts known
    to different precision (C: each one's variances). The majority is of the picture's area, not of its
    pieces: how a surface is cut is arbitrary (a ball cut in four by its shading, a plain floor in one).
    Each piece weighs its pixels n times the share of its variance that is the spread, s^2 / (s^2 + var):
    a piece whose own uncertainty swamps the spread says nothing about it (plain_crossing f18, flat floor
    pieces wandering by +-5 px and a ball cut in pieces with its shadow and reflection raised the spread to
    6.9 px and hid the ball). Spread s solves: the weighted median of (d - c)^2 / (s^2 + var) is
    chi-squared(1)'s median."""
    q50 = 0.4549  # median of chi-squared with one degree of freedom

    def wmedian(x, w):
        o = np.argsort(x)
        cw = np.cumsum(w[o])
        return float(x[o][np.searchsorted(cw, 0.5 * cw[-1])])

    centre, sd = np.zeros(2), np.zeros(2)
    for k in range(2):
        x, var = D[:, k], C[:, k]
        s2 = max(float(1.4826 * np.median(np.abs(x - np.median(x)))) ** 2, 0.02**2)
        c = float(np.median(x))
        for _ in range(iters):
            w = n * s2 / (s2 + var)
            c = wmedian(x, w)
            lo, hi = 0.02**2, 400.0
            for _ in range(40):  # the weighted median of the ratios falls as s grows
                mid = np.sqrt(lo * hi)
                if wmedian((x - c) ** 2 / (mid + var), w) > q50:
                    lo = mid
                else:
                    hi = mid
            s2 = np.sqrt(lo * hi)
        centre[k], sd[k] = c, np.sqrt(s2)
    return centre, np.maximum(sd, 0.02)


LDEBUG = None  # a dict to receive layer_regions' internals (evaluation only)


import os as _os

STILL_PX = float(_os.environ.get("STILL_PX", "1.0"))  # (flag still1px) a frame's motion this small is not told from still: the user's x, at most 7
CARRY_LAMBDA = 0.5  # (flag carry) the share of last frame's evidence that still counts: a half-life of one frame


def layer_regions(pairs: list, H, frame_now, frame_then, objects, cache: dict, camera=None, memory=None, floor=None) -> list[dict]:
    """Moving things as layers of the whole frame's pieces, decided together (flag layers).

    1. Each piece's own shift, on the piece and its outer edges (guesses: staying put, and the pairing
       motions of the patches over it).
    2. Staying put allows the frame's own error of H: the robust spread of all pieces' shifts (the still
       majority), chance ALPHA outside it.
    3. A piece's pixels vote its own shift against the best still shift; significant = it moves.
    4. Independent support: the votes again without the bands it shares with other moving pieces. An edge
       two moving sides share may belong to either; a flat piece whose only evidence is such an edge has no
       motion of its own (a still floor strip beside the ball).
    5. Adjacent moving pieces are one layer when one affine motion explains them no worse than their own
       shifts (a body nearing or turning moves its parts slightly differently; a slip between two things
       does not fit one affine).
    6. Pieces without evidence either way go with what they are closer to (the user's rule): a piece shown
       still stays out; an enclosed piece joins; a touching piece joins if the network calls it an object
       and its colour is nearer the layer's than its other neighbours'.
    Returns regions in moving_regions' format."""
    import motion_evidence as ME

    soft_now, soft_then, valid, level = _frames(H, frame_now, frame_then, cache)
    h_img, w_img = frame_now.shape[:2]
    if "pieces" not in cache:
        cache["pieces"] = partition(frame_now, noise_edges(soft_now), MIN_TEST)
    lab = cache["pieces"]
    if "piece_boxes" not in cache:
        cache["piece_boxes"] = _piece_boxes(lab)
    boxes, areas = cache["piece_boxes"]
    big = 0.25 * (FULL_AREA if FULL_AREA is not None else h_img * w_img)
    z1 = ME.Z(2.0 * ME.ALPHA)
    n_eff = lambda m: max(m / ME.CORR_LEN**2, 1.0)
    k5 = np.ones((5, 5), np.uint8)

    guesses: dict[int, list] = {}
    for p in pairs:
        n = p["new"]
        x, y, w, h = n.box
        for q in np.unique(lab[y : y + h, x : x + w][n.mask]):
            if q > 0:
                guesses.setdefault(int(q), []).append(np.asarray(p["flow"], float))

    info: dict[int, dict] = {}
    for q in range(1, len(areas)):
        if areas[q] < MIN_TEST or areas[q] > big:
            continue
        sy, sx = boxes[q - 1]
        if ROI_WINDOW is not None and (sx.stop <= ROI_WINDOW[0] or sx.start >= ROI_WINDOW[1] or sy.stop <= ROI_WINDOW[2] or sy.start >= ROI_WINDOW[3]):
            continue  # (flag roi) a piece away from the target's window: not measured this frame
        b0, b1, a0, a1 = max(0, sy.start - 3), min(h_img, sy.stop + 3), max(0, sx.start - 3), min(w_img, sx.stop + 3)
        own_l = cv2.dilate((lab[b0:b1, a0:a1] == q).astype(np.uint8), k5) > 0
        oy, ox = np.nonzero(own_l)
        best = None
        tried = []
        for g in [np.zeros(2)] + guesses.get(q, []):
            d = _best_shift(soft_now, soft_then, own_l, a0, b0, g, 6)
            if d is not None:
                tried.append(d)
            if "precise" in FLAGS and d is not None and np.abs(d - np.asarray(g, float)).max() >= 6 - 0.5:
                # the guess itself, only where the search ended on its edge (a whole-pixel guess beside every
                # search rounds still pieces to exactly 0; one where the search could not run, a piece along the
                # picture's border, would enter the still estimate with its whole area at exactly 0)
                tried.append(np.asarray(g, float))
        for d in tried:
            r = _residual(soft_now, soft_then, valid, oy + b0, ox + a0, d)
            if "precise" in FLAGS:
                # robust: a pixel no shift of it explains costs the noise level and no more (a still pillar
                # face with a ball passing in front: plain_crossing f21, the ball's rim dragged it 8.5 px)
                cost = float(np.nanmean(np.minimum(r, level))) if np.isfinite(r).any() else np.inf
            else:
                cost = float(np.nanmean(r)) if np.isfinite(r).any() else np.inf
            if best is None or cost < best[0]:
                best = (cost, d, r)
        if best is None:
            continue
        info[q] = dict(d=best[1], r=best[2], ys=oy + b0, xs=ox + a0, box=(b0, b1, a0, a1), own=own_l)
        if "precise" in FLAGS:
            info[q]["cov"] = _shift_cov(soft_now, soft_then, valid, oy + b0, ox + a0, best[1], cache["unit"], level)
    if not info:
        return []

    # 2. the still hypothesis: H, with this frame's own spread of the still majority
    D = np.array([v["d"] for v in info.values()])
    if "precise" in FLAGS:
        n_px = np.array([float(len(v["ys"])) for v in info.values()])
        if "floorstill" in FLAGS and floor is not None and floor.shape == (h_img, w_img):
            # the floor is still and H is exact for it: the still hypothesis from the floor's pieces, each weighed
            # by its share the network calls floor (a big still pillar face or a mover cannot pull it). With
            # hardly any floor in sight, from all pieces as before.
            share = np.array([float((floor[v["ys"], v["xs"]] > 0.5).mean()) for v in info.values()])
            if (n_px * share).sum() >= 0.05 * h_img * w_img:
                n_px = n_px * share
        centre, sd = _still_spread(D, np.array([np.diag(v["cov"]) for v in info.values()]), n_px)
    else:
        centre = np.median(D, axis=0)
        sd = np.maximum(1.4826 * np.median(np.abs(D - centre), axis=0), 0.02)
    global LAST_STILL
    if STILL_OVERRIDE is not None:
        centre, sd = np.asarray(STILL_OVERRIDE[0], float), np.asarray(STILL_OVERRIDE[1], float)  # (flag roi) the picture's
    else:
        LAST_STILL = (centre.copy(), sd.copy())
    gate = ME.chi2_level(ME.ALPHA, 2)
    if "still1px" in FLAGS:
        # the user's rule (2026-11-09): a frame's motion of 1 px or less need not be told from still; the still
        # set grows by 1 px at the same chance level (its ellipse at the gate reaches 1 px further)
        sd = np.sqrt(sd**2 + STILL_PX**2 / gate)
    sset = (centre[None, :], np.diag(sd**2)[None, :, :])

    def mass(votes):
        # for and against, each a count of pixels (votes may carry fractions of earlier frames' evidence)
        votes = np.asarray(votes, np.float32)
        return float(np.clip(votes, 0, None).sum()), float(np.clip(-votes, 0, None).sum())

    def significant(votes, sign=1):
        pos, neg = mass(votes)
        m = pos + neg
        if m <= 0:
            return False
        share = (pos if sign > 0 else neg) / m
        return share > 0.5 + z1 * 0.5 / np.sqrt(n_eff(m))

    ones_img = np.ones((h_img, w_img), np.uint8)

    def allv(v):
        # its votes on its own pixels now, and (trailedge) on its trailing strip a frame ago
        return np.concatenate([np.asarray(v["vote"], np.float32), np.asarray(v.get("bvote", np.zeros(0)), np.float32)])

    # 3. votes: own shift against the best still shift. A still point off the floor slides along its epipolar
    # line by its parallax when the camera moves (walker f105: a still pole, the robot stepping, read as moving):
    # the still set at each piece is that segment (still_set), moved by the frame's own offset and widened by
    # its own spread.
    for q, v in info.items():
        piece_set = sset
        # (its own shift's uncertainty weighs it in the still estimate only: its pixels' votes already say how
        # well its shift and still explain it. Gating on it silenced a flat turning face: walker f150.)
        off = float((((v["d"] - centre) / sd) ** 2).sum())
        if off > gate and camera is not None:
            b0, b1, a0, a1 = v["box"]
            seg = still_set(camera, H, float(v["xs"].mean()), float(v["ys"].mean()), steps=12)
            if seg is not None:
                piece_set = (seg[0] + centre[None, :], seg[1] + piece_set[1])
                if _allowed(piece_set, np.array([[v["d"][0]]]), np.array([[v["d"][1]]]))[0, 0]:
                    off = 0.0
        if off <= gate:
            v["vote"] = np.zeros(len(v["ys"]), np.int8)  # its own shift is a still one: nothing tells them apart
            v["s"] = v["d"]
            continue
        b0, b1, a0, a1 = v["box"]
        s = _still_shift(soft_now, soft_then, v["own"], a0, b0, piece_set)
        r_s = _residual(soft_now, soft_then, valid, v["ys"], v["xs"], s)
        r_d = v["r"]
        ok = np.isfinite(r_s) & np.isfinite(r_d) & (np.abs(np.nan_to_num(r_s) - np.nan_to_num(r_d)) > level)
        if "ownvotes" in FLAGS:
            # its votes on its own pixels and the lines between pieces only: the band beyond belongs to its
            # neighbours, and their staying put is their evidence, not this piece's (walker_on_tile f19: a flat
            # red face whose 2-px band over a still box and checked tiles outvoted its own edge 413 to 348)
            ok &= np.isin(lab[v["ys"], v["xs"]], (q, -1, 0))
        vote = np.zeros(len(v["ys"]), np.int8)
        vote[ok] = np.where(r_d[ok] < r_s[ok], 1, -1)
        v["vote"], v["s"] = vote, s
        if "trailedge" in FLAGS:
            # (trailedge) the trailing edge, read backwards: where the piece was a frame ago by its own shift and
            # is not now. Moving by d, what was there is now d further on; staying, it would still be there
            # (walker_on_tile f20: the red face's left strip, red then and floor now: a flat face's best
            # evidence, which its own pixels now cannot see). A vote for moving needs the shift to explain it,
            # as anything arriving in front would also hide what was there.
            pm = np.zeros((h_img, w_img), np.uint8)
            pm[b0:b1, a0:a1] = lab[b0:b1, a0:a1] == q
            was = cv2.warpAffine(pm, np.float32([[1, 0, -v["d"][0]], [0, 1, -v["d"][1]]]), (w_img, h_img), flags=cv2.INTER_NEAREST)
            tys, txs = np.nonzero((was > 0) & (pm == 0) & (valid > 0))
            if len(tys):
                rb_d = _residual(soft_then, soft_now, ones_img, tys, txs, -np.asarray(v["d"], float))
                rb_s = _residual(soft_then, soft_now, ones_img, tys, txs, -np.asarray(s, float))
                okb = np.isfinite(rb_s) & np.isfinite(rb_d) & (np.abs(np.nan_to_num(rb_s) - np.nan_to_num(rb_d)) > level)
                bv = np.zeros(len(tys), np.int8)
                bv[okb] = np.where(rb_d[okb] < rb_s[okb], 1, -1)
                bv[(bv > 0) & ~(rb_d <= level)] = 0
                v["bys"], v["bxs"], v["bvote"] = tys, txs, bv
    # Provisional candidates: its own shift lies outside the still set and its votes lean to it. Small pieces
    # of one body are each too few to be significant alone (a ball cut in six by its shading:
    # pulsing_light_circle f73); significance is asked of the group they form (step 4).
    def leans(votes):
        pos, neg = mass(votes)
        return pos > neg

    cand = {q for q, v in info.items() if leans(allv(v))}
    # What a moving piece uncovered (where it was, not where it is) showed that piece a frame ago: those
    # pixels have no counterpart then, and any motion may win there by chance (a carpet piece in the ball's
    # wake measured the ball's motion: carpet_rolling f5). Their votes are left out, and the candidates read
    # again.
    # (A piece's own trailing edge is its evidence: only the wakes of the others are left out of its votes.)
    wake = np.zeros((h_img, w_img), np.uint8)  # how many candidates' wakes cover each pixel
    own_wake = {}
    was_all = np.zeros((h_img, w_img), np.uint8)  # (borrowed) how many candidates were at each pixel a frame ago
    own_was = {}
    for q in cand:
        v = info[q]
        b0, b1, a0, a1 = v["box"]
        pm = np.zeros((h_img, w_img), np.uint8)
        pm[b0:b1, a0:a1] = lab[b0:b1, a0:a1] == q
        M = np.float32([[1, 0, -v["d"][0]], [0, 1, -v["d"][1]]])
        was = cv2.warpAffine(pm, M, (w_img, h_img), flags=cv2.INTER_NEAREST)
        w_q = cv2.dilate(was, np.ones((5, 5), np.uint8)) & (1 - pm)
        own_wake[q] = w_q
        wake += w_q
        if "borrowed" in FLAGS:
            own_was[q] = cv2.dilate(was, np.ones((5, 5), np.uint8))
            was_all += own_was[q]

    def borrowed(k, ys_, xs_, d, keep=()):
        # (flag borrowed) a pixel whose evidence for moving by d came from where another mover was a frame ago:
        # traced back by d it lands in that mover's former place (a carpet piece in the ball's wake matching the
        # ball's old colours: carpet_rolling f5). Traced back onto its own former place it is its own evidence
        # (walker_on_tile f19: a red face's trailing strip lay in its side face's wake and was its best evidence).
        py = np.clip(np.round(ys_ - d[1]).astype(int), 0, h_img - 1)
        px = np.clip(np.round(xs_ - d[0]).astype(int), 0, w_img - 1)
        n = was_all[py, px].astype(np.int16)
        for k_ in (k, *keep):
            if k_ in own_was:
                n -= own_was[k_][py, px]
        return n > 0

    if "borrowed" in FLAGS and was_all.any():
        for q, v in info.items():
            v["vote"] = np.where(borrowed(q, v["ys"], v["xs"], v["d"]), 0, v["vote"]).astype(np.int8)
        cand = {q for q, v in info.items() if leans(allv(v))}
    elif wake.any():
        is_floor = floor > 0.5 if "floorwake" in FLAGS and floor is not None and floor.shape == (h_img, w_img) else None
        for q, v in info.items():
            others = wake[v["ys"], v["xs"]].astype(np.int16) - (own_wake[q][v["ys"], v["xs"]] if q in own_wake else 0)
            out_ = others > 0
            if is_floor is not None:
                # (floorwake) what a mover uncovers is what lay behind it: the floor. A pixel in another mover's
                # wake that is not floor now shows something else in front, perhaps this piece moving with it
                # (walker_on_tile f19: a red face's strip where its side face had been)
                out_ &= is_floor[v["ys"], v["xs"]]
            if "wakefit" in FLAGS:
                # (wakefit) a mismatch under "still" in another mover's wake may be that mover leaving, not this
                # piece arriving. It is this piece's evidence only if its own motion explains what is there now
                # (walker_on_tile f20: the red face's strip where its side face had been fits the face moved by
                # its d; uncovered floor fits no motion of the floor: carpet_rolling f5)
                out_ &= ~((v["vote"] > 0) & (v["r"] <= level))
            v["vote"] = np.where(out_, 0, v["vote"]).astype(np.int8)
        cand = {q for q, v in info.items() if leans(allv(v))}
    # (flag carry) the evidence each piece's material gathered in earlier frames: the map of last frame's votes,
    # carried by the camera (H), read where each piece was a frame ago by its own shift, at CARRY_LAMBDA. A piece
    # moving with something reads its own history; a still piece reads its own place.
    E_still = None
    if "carry" in FLAGS and memory is not None and memory.get("E") is not None and memory["E"].shape == (h_img, w_img):
        E_still = cv2.warpPerspective(memory["E"], H, (w_img, h_img), flags=cv2.INTER_NEAREST)

    def carried(ys_, xs_, d, r_d=None):
        # only where the pixel is the same stuff it was: explained by d (its residual within the noise level).
        # Floor a ball has just uncovered stands where the ball was, d = 0, but was the ball a frame ago, and must
        # not take over the ball's evidence (tile_fast f70: a floor piece joined the ball on it).
        if E_still is None:
            return np.zeros(len(ys_), np.float32)
        py = np.round(ys_ - d[1]).astype(int)
        px = np.round(xs_ - d[0]).astype(int)
        inside = (py >= 0) & (py < h_img) & (px >= 0) & (px < w_img)
        if r_d is None:
            r_d = _residual(soft_now, soft_then, valid, ys_, xs_, d)
        inside &= np.isfinite(r_d) & (np.nan_to_num(r_d, nan=np.inf) <= level)
        out = np.zeros(len(ys_), np.float32)
        out[inside] = CARRY_LAMBDA * E_still[py[inside], px[inside]]
        return out

    if "carry" in FLAGS:
        E_new = np.zeros((h_img, w_img), np.float32)
        for q, v in info.items():
            v["vote"] = v["vote"].astype(np.float32) + carried(v["ys"], v["xs"], v["d"], v["r"])
            mine = lab[v["ys"], v["xs"]] == q
            E_new[v["ys"][mine], v["xs"][mine]] = v["vote"][mine]
        if memory is not None:
            memory["E"] = E_new
        cand = {q for q, v in info.items() if leans(allv(v))}
    still = {q for q, v in info.items() if significant(allv(v), -1)}

    # 4. layers of candidates: adjacent ones that one affine motion explains (a body nearing or turning moves its
    # parts slightly differently; a slip between two things does not fit one affine)
    parent = {q: q for q in cand}
    things: dict[int, float] = {}

    def thing_of(q):
        if q not in things:
            b0, b1, a0, a1 = info[q]["box"]
            things[q] = float(objects[b0:b1, a0:a1][lab[b0:b1, a0:a1] == q].mean())
        return things[q]

    def root(q):
        while parent[q] != q:
            parent[q] = parent[parent[q]]
            q = parent[q]
        return q

    for q in sorted(cand):
        v = info[q]
        b0, b1, a0, a1 = v["box"]
        ring = cv2.dilate(v["own"].astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
        for o in np.unique(lab[b0:b1, a0:a1][ring]):
            o = int(o)
            if o <= q or o not in cand or root(o) == root(q):
                continue
            if objects is not None and (thing_of(q) >= 0.5) != (thing_of(o) >= 0.5):
                continue  # the network puts them on different sides (a shadow moves with its object): as pieces2
            w_ = info[o]
            # Each one's motion, measured on itself alone, must explain the other better than staying put
            # (both ways; the band they share and the wakes left out as in their votes). A motion fitted to
            # both at once bends to fit a still neighbour too (walker f106: an affine over the box and a
            # still pole turned until it fitted the pole); a body's parts moving slightly differently still
            # each explain the other better than standing still does.
            ok_both = True
            for a_, b_, other in ((v, w_, o), (w_, v, q)):
                bb0, bb1, ba0, ba1 = b_["box"]
                near = cv2.dilate((lab[bb0:bb1, ba0:ba1] == (q if other == o else o)).astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
                sel = ~near[b_["ys"] - bb0, b_["xs"] - ba0]
                ys_, xs_ = b_["ys"][sel], b_["xs"][sel]
                if len(ys_) < MIN_TEST:
                    ok_both = False
                    break
                r_p = _residual(soft_now, soft_then, valid, ys_, xs_, a_["d"])
                r_s = _residual(soft_now, soft_then, valid, ys_, xs_, b_["s"])
                ok2 = np.isfinite(r_p) & np.isfinite(r_s) & (np.abs(np.nan_to_num(r_p) - np.nan_to_num(r_s)) > level)
                if "borrowed" in FLAGS:
                    if was_all.any():
                        ok2 &= ~borrowed(q, ys_, xs_, a_["d"], keep=(o,))
                elif wake.any():
                    # (floorwake: and only where the floor shows now, as in the votes)
                    # the wakes of other movers only: a flat face's evidence is its edges, its leading edge is
                    # the band they share and its trailing edge lies in its own wake (wood_fast f57: two faces
                    # of a cube with nothing left to compare)
                    others = wake[ys_, xs_].astype(np.int16)
                    for k_ in (q, o):
                        if k_ in own_wake:
                            others -= own_wake[k_][ys_, xs_]
                    if "floorwake" in FLAGS and floor is not None and floor.shape == (h_img, w_img):
                        others = np.where(floor[ys_, xs_] > 0.5, others, 0)
                    if "wakefit" in FLAGS:
                        ok2 &= (others <= 0) | (r_p <= level)
                    else:
                        ok2 &= others <= 0
                if not (ok2.any() and (r_p[ok2] < r_s[ok2]).sum() > (r_p[ok2] > r_s[ok2]).sum()):
                    ok_both = False
                    break
            if ok_both:
                parent[root(o)] = root(q)
    groups: dict[int, list] = {}
    for q in cand:
        groups.setdefault(root(q), []).append(q)
    groups = {k: g for k, g in groups.items() if significant(np.concatenate([allv(info[q]) for q in g]))}
    cand = {q for g in groups.values() for q in g}

    # 5. who owns a moving edge two layers share. A layer whose other pixels (the bands it shares with other
    # candidate layers left out) say it stays put is background with something in front: the moving edge is
    # the other's (a floor piece round the ball). Repeat until none is dropped; then a layer moves if what is
    # left of its own evidence says so (a flat strip whose one moving edge is the ball's has none left).
    def kept_votes(key, among):
        members = groups[key]
        others = [q for k in among if k != key for q in groups[k]]
        out_v = []
        for q in members:
            v = info[q]
            b0, b1, a0, a1 = v["box"]
            near = cv2.dilate(np.isin(lab[b0:b1, a0:a1], others).astype(np.uint8), np.ones((7, 7), np.uint8)) > 0 if others else np.zeros(v["own"].shape, bool)
            out_v.append(v["vote"][~near[v["ys"] - b0, v["xs"] - a0]])
            if len(v.get("bvote", ())):
                bn = cv2.dilate(np.isin(lab, others).astype(np.uint8), np.ones((7, 7), np.uint8)) > 0 if others else np.zeros((h_img, w_img), bool)
                out_v.append(v["bvote"][~bn[v["bys"], v["bxs"]]])
        return np.concatenate(out_v)

    active = set(groups)
    while True:
        drop = {k for k in active if significant(kept_votes(k, active), -1)}
        if not drop:
            break
        active -= drop
        for k in drop:
            still |= set(groups[k])
    layers = {k: groups[k] for k in active if significant(kept_votes(k, active))}
    moving = {q for k in layers for q in layers[k]}
    root_of = {q: k for k in layers for q in layers[k]}
    if LDEBUG is not None:
        LDEBUG.update(info=info, cand=cand, still=still, moving=moving, centre=centre, sd=sd, groups=groups)

    # 6. the layer's motion (one affine over its members' own pixels), then the pieces around it: each asked
    # on its own pixels (the band along the layer left out) whether the layer's motion or staying put explains
    # it better. Shown still: background. Shown moving with it: in. Undecided (nothing there to read): with what
    # it is closer to (the user's rule): enclosed, in; touching, in if the network calls it an object and its
    # colour is nearer the layer's than its other neighbours'.
    lab_img = cv2.cvtColor(frame_now, cv2.COLOR_RGB2LAB).astype(np.float32)
    out = []
    taken = np.zeros((h_img, w_img), bool)
    for key, members in layers.items():
        ys = np.concatenate([info[q]["ys"] for q in members])
        xs = np.concatenate([info[q]["xs"] for q in members])
        d0 = np.average([info[q]["d"] for q in members], axis=0, weights=[len(info[q]["ys"]) for q in members])
        if len(ys) > 50:
            a, A, c = _affine_fit(soft_now, soft_then, valid, ys, xs, d0)
        else:
            a, A, c = np.asarray(d0, float), np.zeros((2, 2)), np.array([xs.mean(), ys.mean()])
        mask = np.isin(lab, members)
        mask = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8)) > 0  # seams
        cs, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        filled = cv2.drawContours(np.zeros((h_img, w_img), np.uint8), cs, -1, 1, -1) > 0
        enclosed = set(np.unique(lab[filled & ~mask]).tolist()) - {-1, 0}
        ring = (cv2.dilate(filled.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0) & ~filled
        touching = set(np.unique(lab[ring]).tolist()) - {-1, 0}
        band = cv2.dilate(mask.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
        # and where the layer was a frame ago: what it uncovered showed the layer then, and whatever it is it
        # looks to move with the layer (carpet_rolling f12: the carpet in the ball's wake voted 177 to 8 for
        # the ball's motion; join_by_motion leaves this out too)
        M = np.float32([[1, 0, -d0[0]], [0, 1, -d0[1]]])
        band |= cv2.dilate(cv2.warpAffine(mask.astype(np.uint8), M, (w_img, h_img), flags=cv2.INTER_NEAREST), np.ones((7, 7), np.uint8)) > 0
        layer_col = lab_img[mask].mean(axis=0)
        add = np.zeros((h_img, w_img), bool)
        for q in enclosed | touching:
            if q in moving or areas[q] > big:
                continue
            inside = q in enclosed
            sy, sx = boxes[q - 1]
            b0, b1, a0, a1 = max(0, sy.start - 3), min(h_img, sy.stop + 3), max(0, sx.start - 3), min(w_img, sx.stop + 3)
            pm_l = lab[b0:b1, a0:a1] == q
            own_l = (cv2.dilate(pm_l.astype(np.uint8), k5) > 0) & ~band[b0:b1, a0:a1]
            verdict = 0
            if own_l.sum() >= MIN_TEST:
                oy, ox = np.nonzero(own_l)
                oy, ox = oy + b0, ox + a0
                r_l = _affine_residual(soft_now, soft_then, valid, oy, ox, a, A, c)
                s = _still_shift(soft_now, soft_then, own_l, a0, b0, sset)
                r_s = _residual(soft_now, soft_then, valid, oy, ox, s)
                ok = np.isfinite(r_l) & np.isfinite(r_s) & (np.abs(np.nan_to_num(r_l) - np.nan_to_num(r_s)) > level)
                vote = np.zeros(len(oy), np.int8)
                vote[ok] = np.where(r_l[ok] < r_s[ok], 1, -1)
                if "carry" in FLAGS:
                    vote = vote.astype(np.float32) + carried(oy, ox, np.asarray(a, float) + A @ (np.array([ox.mean(), oy.mean()]) - c), r_l)
                verdict = 1 if significant(vote) else -1 if significant(vote, -1) else 0
            if LDEBUG is not None:
                LDEBUG.setdefault("step6", []).append((key, q, inside, int(own_l.sum()), verdict, None if own_l.sum() < MIN_TEST else (int((vote > 0).sum()), int((vote < 0).sum()), len(vote))))
            if verdict < 0:
                continue
            pm = np.zeros((h_img, w_img), bool)
            pm[b0:b1, a0:a1] = pm_l
            if objects is not None and float(objects[pm].mean()) < 0.5:
                continue  # the network says it is not an object: it does not join one (as pieces2)
            if verdict > 0 or inside:
                add |= pm
                continue
            if "strictjoin" in FLAGS:
                continue  # (user, 2026-11-16) touching, its motion not told: unknown is no evidence, it does not join
            if "strictjoin2" in FLAGS and own_l.sum() >= MIN_TEST:
                continue  # (2026-11-16) tested on enough of its own pixels and still not told (a strip along the motion, a
                # same-coloured still thing): no evidence, it does not join; a piece too small to test keeps the old rule
            around = (cv2.dilate(pm_l.astype(np.uint8), k5) > 0) & ~pm_l & ~mask[b0:b1, a0:a1] & (lab[b0:b1, a0:a1] > 0)
            col = lab_img[pm].mean(axis=0)
            if not around.any():
                add |= pm
            elif np.linalg.norm(col - layer_col) < np.linalg.norm(col - lab_img[b0:b1, a0:a1][around].mean(axis=0)):
                add |= pm
        mask = filled & ~np.isin(lab, [q for q in enclosed if not add[lab == q].any()]) | add
        mask = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8)) > 0
        mask &= ~taken
        if mask.sum() < MIN_TEST:
            continue
        taken |= mask
        my_, mx_ = np.nonzero(mask)
        cen = np.array([mx_.mean(), my_.mean()])
        flow = np.asarray(a, float) + A @ (cen - c)
        if np.hypot(*(flow - np.asarray(d0))) > 3.0 + 0.5 * np.hypot(*(np.asarray(d0) - centre)):
            flow = np.asarray(d0, float)  # an affine wild beyond its pixels (a thin layer): the measured shift
        votes = np.concatenate([allv(info[q]) for q in members])
        pos, neg = mass(votes)
        m = pos + neg
        share = pos / max(m, 1e-9)
        thing = float(objects[mask].mean()) if objects is not None else 1.0
        patch = as_patch(mask, frame_now)
        z = (share - 0.5) * 2.0 * np.sqrt(n_eff(m))
        out.append(dict(
            new=patch, old=patch, flow=flow - centre, shift=flow - centre,  # beyond the still majority's own shift
            loom=float(0.5 * np.trace(A) * np.sqrt(patch.area / np.pi)), object=thing,
            rim=share, total=share * (0.75 + 0.25 * thing), all=1.0, move=float(np.hypot(*(flow - centre))), left=1.0, joined=True,
            # the order: motion's evidence as a log-likelihood ratio (z^2 / 2, signed) plus the network's prior
            # log-odds that it is an object (a reflection can move with all the evidence of the ball)
            z=z, rank=float(np.sign(z) * z * z / 2.0 + np.log(np.clip(thing, 0.01, 0.99) / (1.0 - np.clip(thing, 0.01, 0.99)))), members=len(members),
        ))
    return sorted(out, key=lambda r: -r["rank"])  # the network's word weighs as in moving_regions' total


FLAT_CELL = 16  # px: a boundary is tested in pieces this long, each about two MIN_EDGE (an edge's least length)
FLAT_BAND = 5  # px each side: past the blur's reach (3 sigma of 1.1 px) plus the outline's own pixel


def boundary_contrast(lab: np.ndarray, soft: np.ndarray, unit: float):
    """For each pair of touching pieces: does colour change across their boundary at all? (user, 2026-11-11:
    plain floor cut into pieces by noise edges; one piece's outline had no colour change, 0.22 grey levels
    against a noise of 0.1 on its band means.) Canny's weak threshold lets one chance-strong pixel lead a
    chain through noise; the watershed closes the gaps where regions meet. Here many pixels decide: along
    the boundary, cells of FLAT_CELL px; in each, the mean colour of each side's band (FLAT_BAND px) and the
    difference's chi = sum_c d_c^2 / var_c, var_c = (unit / 2) CORR_LEN^2 (1/n_a + 1/n_b) (unit: the per-channel
    variance of a blurred pixel's two-frame difference, twice one frame's; CORR_LEN^2: the area the blur makes
    pixels share). Returns {(a, b): largest cell chi} for a < b; chi2(3) under no change; None where no cell
    has MIN_TEST pixels each side (touching at a point: untested)."""
    import motion_evidence as ME

    h, w = lab.shape
    ker = np.ones((3, 3), np.uint8)
    band = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * FLAT_BAND + 1,) * 2)
    out = {}
    ids = [int(q) for q in np.unique(lab) if q > 0]
    near = {q: cv2.dilate((lab == q).astype(np.uint8), ker, iterations=2) > 0 for q in ids}
    var = unit / 2.0 * ME.CORR_LEN**2
    for a in ids:
        ys, xs = np.nonzero(near[a])
        cand = set(int(x) for x in np.unique(lab[ys, xs]) if x > a)
        for b in cand:
            zone = near[a] & near[b]
            zy, zx = np.nonzero(zone)
            if not len(zy):
                continue
            best = None  # no cell testable: unknown, not flat (user: staying is not abstaining)
            cells = (zy // FLAT_CELL) * (w // FLAT_CELL + 1) + zx // FLAT_CELL
            for c in np.unique(cells):
                k = cells == c
                cz = np.zeros((h, w), np.uint8)
                cz[zy[k], zx[k]] = 1
                reach = cv2.dilate(cz, band) > 0
                ma, mb = reach & (lab == a), reach & (lab == b)
                na, nb = int(ma.sum()), int(mb.sum())
                if min(na, nb) < MIN_TEST:
                    continue
                d = soft[ma].mean(0) - soft[mb].mean(0)
                ch = float((d**2).sum() / (var * (1.0 / na + 1.0 / nb)))
                best = ch if best is None else max(best, ch)
            out[(a, b)] = best
    return out


def merge_flat(lab: np.ndarray, soft: np.ndarray, unit: float) -> np.ndarray:
    """Join touching pieces whose whole boundary shows no colour change beyond chance ALPHA (boundary_contrast),
    the flattest first; never two groups between which some pair does show a change. The watershed lines
    between joined pieces go; the rest stay."""
    import motion_evidence as ME

    chi = boundary_contrast(lab, soft, unit)
    lim = ME.chi2_level(ME.ALPHA, 3)
    edge_pairs = {p for p, c in chi.items() if c is None or c > lim}  # a change, or unknown: not joined across
    # An accidental alignment (user, 2026-11-11: camo f155, the box's top face, a 4 px strip between the box's
    # front and the green body behind, touched the floor at one point where their colours met; joined, the top
    # face would be floor: the box thin and hollow and the body behind cut just along its edge). Not joined:
    # a piece too thin for a deep strip on either side (under 2 BLEED px), whose contact is shorter than an
    # edge (MIN_EDGE) and whose outline elsewhere is all real edges. 2-D only, no depth: depth comes later,
    # from the occlusions between the regions this step makes (user, 2026-11-11). So here: when in doubt, do not
    # join. Pieces kept apart can be joined later once depth says they are one surface; a wrong join deletes
    # the boundary for good. On the calibration scenes this holds back 0.9 % of the flat pairs (left apart).
    BLEED, MIN_EDGE = 4, 8  # as edge_vel5 / edge_vel4
    k3 = np.ones((3, 3), np.uint8)
    near = {}

    def nr(q):
        if q not in near:
            near[q] = cv2.dilate((lab == q).astype(np.uint8), k3, iterations=2) > 0
        return near[q]

    for (a, b), c in list(chi.items()):
        if c is None or c > lim:
            continue
        ma, mb = lab == a, lab == b
        sq = a if ma.sum() <= mb.sum() else b
        ms = ma if sq == a else mb
        dt = cv2.distanceTransform(np.pad(ms.astype(np.uint8), 1), cv2.DIST_L2, 5)[1:-1, 1:-1]
        if 2 * float(dt.max()) >= 2 * BLEED:
            continue
        contact = nr(a) & nr(b)
        if (contact & (ma | mb | (lab == -1))).sum() / 2.0 >= MIN_EDGE:
            continue
        rest = nr(sq) & ~ms & ~contact
        strong = np.zeros_like(rest)
        for (x, y) in edge_pairs:
            if sq in (x, y) and chi[(x, y)] is not None:
                strong |= nr(y if x == sq else x)
        if (rest & strong).sum() >= 0.95 * max(rest.sum(), 1):
            edge_pairs.add((a, b))
            chi[(a, b)] = np.inf
    group = {int(q): {int(q)} for q in np.unique(lab) if q > 0}
    for (a, b), c in sorted(((k, v) for k, v in chi.items() if v is not None), key=lambda kv: kv[1]):
        if c > lim or group[a] is group[b]:
            continue
        ga, gb = group[a], group[b]
        if any((min(x, y), max(x, y)) in edge_pairs for x in ga for y in gb):
            continue
        ga |= gb
        for q in gb:
            group[q] = ga
    out = lab.copy()
    for q, g in group.items():
        out[lab == q] = min(g)
    # a watershed line pixel whose labelled neighbours all joined: inside now
    line = np.nonzero(lab == -1)
    pad = np.pad(out, 1, constant_values=-1)
    for y, x in zip(*line):
        nb = pad[y : y + 3, x : x + 3]
        v = np.unique(nb[nb > 0])
        if len(v) == 1:
            out[y, x] = v[0]
    return out
