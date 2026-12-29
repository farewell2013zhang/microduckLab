"""Moving objects from two frames: closed regions, paired, judged on everything at once.

A region enclosed by edges that has a partner in the last frame, looks like it in colour, texture,
size and shape, has really gone somewhere once the camera is taken out, and leaves behind it what a
background would look like. No clue is a gate; they are weighed together on the same region.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from tracker import hue_likeness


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


MIN_AREA = 120  # closed_regions' smallest region


def edge_map(rgb: np.ndarray) -> np.ndarray:
    soft = cv2.GaussianBlur(rgb, (5, 5), 0)
    return np.max([cv2.Canny(soft[..., c], 25, 70) for c in range(3)], axis=0)


def closed_regions(rgb: np.ndarray, min_area: int = MIN_AREA, max_share: float = 0.25) -> list[Patch]:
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


def moving_regions(old_patches, new_patches, H, frame_now, objects=None, frame_then=None, need=0.6, min_move=2.0) -> list[dict]:
    """Everything weighed on the same region. `objects` is the network's first division."""
    edges_then = None
    if frame_then is not None:
        h_img, w_img = frame_now.shape[:2]
        aligned = cv2.warpPerspective(edge_map(frame_then), H, (w_img, h_img))
        edges_then = cv2.dilate(aligned, np.ones((5, 5), np.uint8))  # two pixels of alignment error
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
        p["rim"] = 1.0 if edges_then is None else rim_moved(n, edges_then)
        # A motion is only as good as the pairing it came from: a bad match means nothing moved.
        p["total"] = float(
            max(p["all"], 1e-3) ** 0.35 * max(moved, 1e-3) ** 0.15 * p["left"] ** 0.05 * max(thing, 1e-3) ** 0.15 * max(p["rim"], 1e-3) ** 0.3
        )
        if p["total"] >= need:
            results.append(p)
    # A highlight or shading makes edges inside one object (036i, tile_fast: 60 % of a plain blue
    # ball was edge, the rest in 2-7 pieces). Parts belong to it if they moved alike or their motion
    # cannot be read at all; what lies between (edge, or bits too small to be judged as regions) joins
    # them if it is an object, in the network's word, and has the same hue: shade changes light, not
    # hue. A shadow is not part of it (the network does not call it an object); a still box with
    # the same colour is not either (a region of its own that did not move alike).
    shape = frame_now.shape[:2]
    soft = cv2.cvtColor(cv2.GaussianBlur(frame_now, (5, 5), 0), cv2.COLOR_RGB2LAB).astype(np.float32)
    free = cv2.dilate(edge_map(frame_now), np.ones((3, 3), np.uint8)) == 0
    count, labels, stats, _ = cv2.connectedComponentsWithStats(free.astype(np.uint8), connectivity=4)
    small = (stats[labels, cv2.CC_STAT_AREA] < MIN_AREA) & free
    between = ~free | small  # not a region of its own
    if edges_then is not None:
        # still structure is not a bridge (036i, walker_on_wood: a thin purple pole, all edge, joined
        # a magenta walker): an edge that was there last frame, the camera taken out, did not move
        # (rim_moved's reasoning) if the picture there is also unchanged (a mover now covering the
        # floor's edges is not), nor did a bit enclosed mostly by such edges
        still_edge = ~free & (edges_then > 0) & unchanged(frame_now, frame_then, H)
        near = cv2.dilate(np.where(small, labels, 0).astype(np.float32), np.ones((3, 3), np.uint8)).astype(np.int64)
        ring = ~free & (near > 0)
        hits = np.bincount(near[ring], weights=still_edge[ring].astype(float), minlength=count)
        rims = np.bincount(near[ring], minlength=count)
        still_bit = small & (hits[labels] > 0.5 * np.maximum(rims[labels], 1))
        between &= ~still_edge & ~still_bit
    for p in pairs:
        x, y, w, h = p["new"].box
        between[y : y + h, x : x + w] &= ~p["new"].mask
    if objects is not None:
        between &= objects > 0.5
    for r in sorted(results, key=lambda r: -r["new"].area):
        allowed = between & same_hue(soft, r["new"].lab)
        for p in pairs:
            if p is r or p["new"].area >= 3 * r["new"].area or p.get("object", 0.0) < 0.5:
                continue
            alike = np.hypot(*(p["flow"] - r["flow"])) <= max(3.0, 0.35 * np.hypot(*r["flow"]))
            unread = p["all"] < 0.5  # its own pairing failed: its motion says nothing either way
            if (alike and p["move"] >= 0.5 * r["move"]) or unread:
                x, y, w, h = p["new"].box
                allowed[y : y + h, x : x + w] |= p["new"].mask
        x, y, w, h = r["new"].box
        allowed[y : y + h, x : x + w] |= r["new"].mask
        # what lies between its parts lies within its own size of it
        reach = np.zeros(shape, bool)
        reach[max(0, y - h) : y + 2 * h, max(0, x - w) : x + 2 * w] = True
        allowed &= reach
        n, lab = cv2.connectedComponents(allowed.astype(np.uint8), connectivity=8)
        mine = np.unique(lab[y : y + h, x : x + w][r["new"].mask])
        whole = np.isin(lab, mine[mine > 0])
        # its own highlight, enclosed and not a region of its own, is part of it too
        holes = cv2.connectedComponents((~whole).astype(np.uint8), connectivity=4)[1]
        border = np.unique(np.r_[holes[0], holes[-1], holes[:, 0], holes[:, -1]])
        enclosed = ~whole & ~np.isin(holes, border)
        whole |= enclosed & between
        if whole.sum() > r["new"].area:
            r["new"] = as_patch(whole, frame_now)
    # one thing, one candidate: a part now inside a bigger result is not a thing of its own
    keep = []
    for r in sorted(results, key=lambda r: -r["new"].area):
        if any(_inside(r["new"], k["new"], shape) > 0.5 for k in keep):
            continue
        keep.append(r)
    return sorted(keep, key=lambda r: -r["total"])



def unchanged(frame_now: np.ndarray, frame_then: np.ndarray, H: np.ndarray, slack: int = 2) -> np.ndarray:
    """Per pixel: the last frame, the camera taken out, shows the same grey here within noise
    (3 sigma of a difference of two frames), allowing edges_then's two pixels of alignment error."""
    from scene_tracker import noise_sigma  # late, as tracker's own import
    now = cv2.cvtColor(frame_now, cv2.COLOR_RGB2GRAY).astype(np.float32)
    h, w = now.shape
    then = cv2.warpPerspective(cv2.cvtColor(frame_then, cv2.COLOR_RGB2GRAY), H, (w, h)).astype(np.float32)
    pad = cv2.copyMakeBorder(then, slack, slack, slack, slack, cv2.BORDER_REPLICATE)
    best = np.full((h, w), np.inf, np.float32)
    for dy in range(2 * slack + 1):
        for dx in range(2 * slack + 1):
            best = np.minimum(best, np.abs(now - pad[dy : dy + h, dx : dx + w]))
    return best < 3.0 * np.sqrt(2.0) * max(noise_sigma(now), 0.5)


def same_hue(lab: np.ndarray, ref: np.ndarray, holds: float = 0.6) -> np.ndarray:
    """Per pixel, hue_likeness(pixel, ref) > holds (the memory's 'hue holds' level)."""
    a, b = lab[..., 1:] - 128.0, np.asarray(ref[1:], np.float32) - 128.0
    sa, sb = np.linalg.norm(a, axis=-1), float(np.linalg.norm(b))
    if sb < 6.0:  # grey has no hue: near in colour, as hue_likeness does
        return np.exp(-((np.linalg.norm(a - b, axis=-1) / 12.0) ** 2)) > holds
    cos = (a @ b) / np.maximum(sa * sb, 1e-6)
    like = np.exp(-((np.arccos(np.clip(cos, -1, 1)) / 0.5) ** 2))
    grey = np.exp(-((np.linalg.norm(a - b, axis=-1) / 12.0) ** 2))
    return np.where(sa < 6.0, grey, like) > holds


def as_patch(mask: np.ndarray, rgb: np.ndarray) -> Patch:
    ys, xs = np.nonzero(mask)
    x0, x1, y0, y1 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
    grey = cv2.cvtColor(rgb[y0:y1, x0:x1], cv2.COLOR_RGB2GRAY)
    true_lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)[mask].mean(axis=0)
    return Patch(float(xs.mean()), float(ys.mean()), float(mask.sum()), (int(x0), int(y0), int(x1 - x0), int(y1 - y0)), mask[y0:y1, x0:x1], true_lab, (x1 - x0) / (y1 - y0), grey)


def _inside(a: Patch, b: Patch, shape) -> float:
    """Share of a that lies in b."""
    ma, mb = np.zeros(shape, bool), np.zeros(shape, bool)
    for m, p in ((ma, a), (mb, b)):
        x, y, w, h = p.box
        m[y : y + h, x : x + w] = p.mask
    return float((ma & mb).sum() / max(1, ma.sum()))
