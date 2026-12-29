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
        if area < min_area or area > max_share * h * w:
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


def moving_regions(old_patches, new_patches, H, frame_now, objects=None, frame_then=None, need=0.6, min_move=2.0, camera=None) -> list[dict]:
    """Everything weighed on the same region. `objects` is the network's first division."""
    edges_then = None
    if frame_then is not None:
        h_img, w_img = frame_now.shape[:2]
        aligned = cv2.warpPerspective(edge_map(frame_then), H, (w_img, h_img))
        edges_then = cv2.dilate(aligned, np.ones((5, 5), np.uint8))  # two pixels of alignment error
    cache: dict = {}
    pairs = []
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
            join_by_motion(r, H, frame_now, frame_then, objects)
            if r["new"] is not before and edges_then is not None:
                r["rim"] = rim_moved(r["new"], edges_then)  # of the whole outline, not the first piece's
        kept = []
        for r in results:  # a region mostly inside one already kept is a part of it, found twice
            if any(_inside(r["new"], k["new"]) > 0.5 for k in kept):
                continue
            kept.append(r)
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
    share, m = _votes(r_mov[ok], r_still[ok], level)
    return (share if m else 0.0), np.asarray(d, float)


def _votes(a: np.ndarray, b: np.ndarray, level: float) -> tuple[float, int]:
    """Share of pixels that a explains better than b, among those where they differ by more than noise."""
    told = np.abs(a - b) > level
    m = int(told.sum())
    return (float((a[told] < b[told]).mean()) if m else 0.5), m


def join_by_motion(r: dict, H, frame_now: np.ndarray, frame_then: np.ndarray, objects) -> None:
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
    X0, Y0, X1, Y1 = max(0, x - pad), max(0, y - pad), min(w_img, x + w + pad), min(h_img, y + h + pad)
    soft_now = cv2.GaussianBlur(frame_now, (5, 5), 0).astype(np.float32)
    soft_then = cv2.warpPerspective(cv2.GaussianBlur(frame_then, (5, 5), 0), H, (w_img, h_img)).astype(np.float32)
    valid = cv2.warpPerspective(np.ones((h_img, w_img), np.uint8), H, (w_img, h_img), flags=cv2.INTER_NEAREST)
    valid = cv2.erode(valid, np.ones((5, 5), np.uint8))
    # Fine pieces: every bit enclosed by candidate edges is a piece of its own (too small a seed would
    # let the surroundings flood it); motion decides what joins.
    lab = partition(frame_now[Y0:Y1, X0:X1], noise_edges(soft_now[Y0:Y1, X0:X1]), MIN_TEST)
    full = np.zeros((Y1 - Y0, X1 - X0), bool)
    full[y - Y0 : y - Y0 + h, x - X0 : x - X0 + w] = patch.mask
    ids = [int(a) for a in np.unique(lab[full]) if a > 0 and (full & (lab == a)).sum() >= 0.5 * (lab == a).sum()]
    group = np.isin(lab, ids) | full if ids else full
    seam = lambda m: cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8)) > 0  # over the -1 lines
    group = seam(group)
    flow = np.asarray(r["flow"], float)
    reach = int(8 + 0.5 * np.hypot(*flow))
    n_eff = lambda n: max(n / ME.CORR_LEN**2, 1.0)
    z = ME.Z(ME.ALPHA)
    # Noise of one pixel's residual: the still majority of the window explains itself by staying put.
    # A residual of noise alone (3 channels) is below `level` but with chance ALPHA.
    wy, wx = np.nonzero(valid[Y0:Y1, X0:X1] > 0)
    r0 = _residual(soft_now, soft_then, valid, wy + Y0, wx + X0, (0.0, 0.0))
    r0 = r0[np.isfinite(r0)]
    unit = float(np.median(r0)) / 2.366 if len(r0) > 50 else 4.0  # median of chi-squared with 3 dof
    level = max(unit, 0.1) * ME.chi2_level(ME.ALPHA, 3)
    tried, log = set(), []  # tried: pieces that can never join (too big, not an object)
    while True:  # most certain first: one piece a round, then the region's motion and wake read again
        outlined = cv2.dilate(group.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0  # with its own outline
        ys, xs = np.nonzero(outlined)
        gx0, gy0 = xs.min(), ys.min()
        d = _best_shift(soft_now, soft_then, outlined[gy0 : ys.max() + 1, gx0 : xs.max() + 1], X0 + gx0, Y0 + gy0, flow, reach)
        if d is None:
            break
        ring = cv2.dilate(group.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
        around = set(np.unique(lab[ring & ~group]).tolist()) - set(ids) - tried - {-1, 0}
        best, best_z = None, -np.inf
        for q in sorted(around):
            piece = lab == q
            if piece.sum() > 0.25 * h_img * w_img:
                tried.add(q)
                continue
            qy, qx = np.nonzero(piece)
            thing = 1.0 if objects is None else float(objects[qy + Y0, qx + X0].mean())
            if thing < 0.5:
                tried.add(q)
                log.append((q, "not object"))
                continue
            # Left out: the shared edge, and where the region itself was a frame ago (what it uncovered:
            # background that showed the region last frame looks to move with it, whatever it is).
            near_group = cv2.dilate(group.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
            M = np.float32([[1, 0, -d[0]], [0, 1, -d[1]]])
            was_here = cv2.dilate(cv2.warpAffine(group.astype(np.uint8), M, group.shape[::-1], flags=cv2.INTER_NEAREST), np.ones((7, 7), np.uint8)) > 0
            near_group |= was_here
            own = (cv2.dilate(piece.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0) & ~near_group  # its own outer edges in, the shared edge out
            if own.sum() < MIN_TEST:
                own = piece & ~near_group
            if own.sum() < MIN_TEST:
                own = piece
            oy, ox = np.nonzero(own)
            px0, py0 = ox.min(), oy.min()
            res_with = _residual(soft_now, soft_then, valid, oy + Y0, ox + X0, d)
            res_still = _residual(soft_now, soft_then, valid, oy + Y0, ox + X0, (0.0, 0.0))
            d_own = _best_shift(soft_now, soft_then, own[py0 : oy.max() + 1, px0 : ox.max() + 1], X0 + px0, Y0 + py0, d, reach)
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
                DEBUG.append(dict(piece=(X0, Y0, piece.copy()), group=(X0, Y0, group.copy()), n=float(n), still=a_still / a_with, own=a_with / a_own, flow=np.asarray(d).tolist(),
                                  own_px=(oy[ok] + Y0, ox[ok] + X0), r_with=res_with[ok], r_still=res_still[ok], now=soft_now[Y0:Y1, X0:X1].copy(), then=soft_then[Y0:Y1, X0:X1].copy()))
            z_moves = (vote_moves - 0.5) * 2.0 * np.sqrt(n_eff(m_moves))
            if moves and same and z_moves > best_z:
                best, best_z = piece, z_moves
        if best is None:
            break
        group = seam(group | best)
    r["join_log"] = log
    # What the region wholly encloses is inside it (bits too small to read, the seams between pieces)
    filled = group.copy()
    cs, _ = cv2.findContours(group.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    filled = cv2.drawContours(np.zeros(group.shape, np.uint8), cs, -1, 1, -1) > 0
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
    return np.array([dx[j, i], dy[j, i]])
