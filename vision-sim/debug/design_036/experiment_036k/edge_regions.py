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


def _moving_regions(old_patches, new_patches, H, frame_now, objects=None, frame_then=None, need=0.6, min_move=2.0, history=None):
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
        return [], []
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
    # A highlight or shading makes edges inside one object (036j, tile_fast: 60 % of a plain ball was
    # edge, the rest in 2-7 pieces). Edges are only candidates; motion decides. Each region first takes
    # the edge band and the bits too small to be regions around it (a watershed: they meet where the
    # picture changes most), so neighbours really share a border. A neighbour is part of it when one
    # motion explains the sides of both together, tested with side_motion's own readings at the one
    # stated rate (motion_evidence.one_motion); a neighbour whose motion cannot be read cannot refute
    # it. A shadow is not part of it, though it moves along: the network does not call it an object.
    if history is not None:
        history.link(pairs)
    if history is not None and history.ready() and results:
        _join_parts(results, pairs, history)
    keep = []  # one thing, one candidate: a part now inside a bigger result is not a thing of its own
    for r in sorted(results, key=lambda r: -r["new"].area):
        if not any(_inside(r["new"], k["new"]) > 0.5 for k in keep):
            keep.append(r)
    results = keep
    return sorted(results, key=lambda r: -r["total"]), pairs


def moving_regions(old_patches, new_patches, H, frame_now, objects=None, frame_then=None, need=0.6, min_move=2.0, history=None) -> list[dict]:
    """Everything weighed on the same region. `objects` is the network's first division. `history`
    (RegionHistory) lets parts be judged over several frames; without it no parts are joined."""
    if history is not None:
        history.begin(frame_now, H)
    results, pairs = _moving_regions(old_patches, new_patches, H, frame_now, objects, frame_then, need, min_move, history)
    if history is not None:
        history.end(pairs)
    return results


MIN_AREA = 120  # closed_regions' smallest region


def partition(rgb: np.ndarray) -> np.ndarray:
    """Every pixel to a region: the regions enclosed by edges grow over the edges and the bits too
    small to be regions until they meet (watershed); -1 where they meet."""
    free = cv2.dilate(edge_map(rgb), np.ones((3, 3), np.uint8)) == 0
    count, labels, stats, _ = cv2.connectedComponentsWithStats(free.astype(np.uint8), connectivity=4)
    markers = np.where(stats[labels, cv2.CC_STAT_AREA] >= MIN_AREA, labels, 0).astype(np.int32)
    markers[~free] = 0
    cv2.watershed(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), markers)
    return markers


def _label_of(patch: Patch, labels: np.ndarray) -> int:
    x, y, w, h = patch.box
    found = labels[y : y + h, x : x + w][patch.mask]
    found = found[found > 0]
    return int(np.bincount(found).argmax()) if len(found) else 0


HISTORY = 6  # frames a part is followed back for its motion (0.4 s at 15 fps): evidence grows with it


class RegionHistory:
    """The last frames' pictures, regions (partition labels) and camera maps, and which region each
    region was in the frame before (from the pairing), so a part can be followed back several frames.
    Parts found to be two things keep that verdict (by the ids they carry along their pairing)."""

    def __init__(self):
        self.frames: list[dict] = []
        self.next_id = 1
        self.apart: set[frozenset] = set()

    def ready(self) -> bool:
        return len(self.frames) >= 2

    def begin(self, rgb: np.ndarray, H: np.ndarray) -> None:
        self.frames.append({"rgb": rgb, "lab": partition(rgb), "H": H, "parent": {}, "ids": {}})
        self.frames = self.frames[-(HISTORY + 1) :]

    def end(self, pairs: list[dict]) -> None:
        if not self.frames[-1].get("linked"):
            self.link(pairs)

    def link(self, pairs: list[dict]) -> None:
        """This frame's regions to last frame's (from the pairing), and the ids they carry along.
        Done before parts are joined: joining follows these links back."""
        now = self.frames[-1]
        now["linked"] = True
        if len(self.frames) >= 2:
            then = self.frames[-2]
            for p in pairs:
                a, b = _label_of(p["new"], now["lab"]), _label_of(p["old"], then["lab"])
                if a > 0 and b > 0:
                    now["parent"].setdefault(a, b)
        prev_ids = self.frames[-2]["ids"] if len(self.frames) >= 2 else {}
        for a in np.unique(now["lab"]):
            if a <= 0:
                continue
            b = now["parent"].get(int(a))
            if b is not None and b in prev_ids:
                now["ids"][int(a)] = prev_ids[b]
            else:
                now["ids"][int(a)] = self.next_id
                self.next_id += 1

    def back(self, labels: set[int], k: int) -> set[int] | None:
        """The regions these were in k frames ago, if every one can be followed that far."""
        out = set(labels)
        for step in range(k):
            f = self.frames[-1 - step]
            nxt = set()
            for a in out:
                b = f["parent"].get(a)
                if b is None:
                    return None
                nxt.add(b)
            out = nxt
        return out

    def depth(self, labels: set[int]) -> int:
        k = 0
        while k + 1 < len(self.frames) and self.back(labels, k + 1) is not None:
            k += 1
        return k


def _carry_map(history: RegionHistory, k: int) -> np.ndarray:
    H = np.eye(3)
    for step in range(k, 0, -1):  # oldest first: H_now = H_{t} ... H_{t-k+1}
        H = history.frames[-step]["H"] @ H
    return H


def _join_parts(results, pairs, history: RegionHistory) -> None:
    """Join a moving region with neighbours that one motion explains together, judged against the
    furthest frame both can be followed back to (a part moving against another keeps drifting from it,
    a thing's own shape change does not keep growing). Two things stay two."""
    import motion_evidence as ME

    now = history.frames[-1]
    now_lab, rgb = now["lab"], now["rgb"]
    h, w = now_lab.shape
    grow = lambda m: cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8)) > 0  # over the -1 seams
    fn = ME.features(rgb)
    looks = {}

    def look(k):
        if k not in looks:
            H = _carry_map(history, k)
            earlier = cv2.warpPerspective(history.frames[-1 - k]["rgb"], H, (w, h))
            valid = cv2.warpPerspective(np.ones((h, w), np.uint8), H, (w, h), flags=cv2.INTER_NEAREST) > 0
            fb = ME.features(earlier)
            looks[k] = (H, fb, valid, ME.noise_levels(fn, fb, valid))
        return looks[k]

    objectlike = {_label_of(p["new"], now_lab) for p in pairs if p.get("object", 0.0) >= 0.5}
    for r in sorted(results, key=lambda r: -r["total"]):
        mine = _label_of(r["new"], now_lab)
        if mine <= 0:
            continue
        group, tried = {mine}, set()
        while True:
            body = grow(np.isin(now_lab, list(group)))
            ring = cv2.dilate(body.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
            around = set(np.unique(now_lab[ring & ~body]).tolist()) - group - tried - {-1, 0}
            joined = False
            for q in sorted(around):
                tried.add(q)
                skip = r.setdefault("skips", {})
                if q not in objectlike:
                    skip["not object or not followed"] = skip.get("not object or not followed", 0) + 1
                    continue  # not an object in the network's word (a shadow moves along too), or not followed
                ids = {now["ids"].get(a) for a in group}
                if any(frozenset((i, now["ids"].get(q))) in history.apart for i in ids):
                    skip["two before"] = skip.get("two before", 0) + 1
                    continue  # found to be two things before
                k = min(history.depth(group | {q}), HISTORY)
                if k == 0:
                    skip["no past"] = skip.get("no past", 0) + 1
                    continue
                H, fb, valid, sigma = look(k)
                old = history.frames[-1 - k]["lab"]
                both_now = grow(np.isin(now_lab, list(group | {q})))
                both_then = cv2.warpPerspective(grow(np.isin(old, list(history.back(group | {q}, k)))).astype(np.uint8), H, (w, h), flags=cv2.INTER_NEAREST) > 0
                cs, _ = cv2.findContours(both_now.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
                poly = max(cs, key=len)[:, 0].astype(np.float64)
                # Each part is read where it itself has gone (its own coarse shift, along its own links):
                # read around one shared guess, a part that moved against the other finds no match and
                # drops out, and the test would only ever see the side it was given.
                sides = None
                readings = []
                for k_part, members in enumerate((group, {q})):
                    own_now = grow(np.isin(now_lab, list(members)))
                    own_then = cv2.warpPerspective(grow(np.isin(old, list(history.back(members, k)))).astype(np.uint8), H, (w, h), flags=cv2.INTER_NEAREST) > 0
                    prior = ME.coarse_shift(own_now, own_then & valid, own_now, int(30 * k))
                    got = ME.side_motion(poly, fn, fb, both_now, both_then & valid, valid, sigma, prior=prior, sides_only=True)
                    if got is not None:
                        readings.append((k_part, got))
                if readings:
                    d, var, N, pts, part = [], [], [], [], []
                    for k_part, (prior_, d_, var_, N_, pts_) in readings:
                        d_ = N_ @ np.asarray(prior_, float) - d_  # read past its own prior: the motion along the normal itself
                        inner = np.round(pts_ - 4.0 * N_).astype(int)
                        inner[:, 0] = inner[:, 0].clip(0, w - 1)
                        inner[:, 1] = inner[:, 1].clip(0, h - 1)
                        mine_ = (~body[inner[:, 1], inner[:, 0]]).astype(int) == k_part  # the sides of the part read for
                        d.append(d_[mine_]); var.append(var_[mine_]); N.append(N_[mine_]); pts.append(pts_[mine_]); part.append(np.full(mine_.sum(), k_part))
                    d, var, N, pts, part = (np.concatenate(a) for a in (d, var, N, pts, part))
                    sides = len(d) >= 3
                if sides:
                    one, gain = ME.one_motion(d, var, N, pts, part)
                    r.setdefault("tests", []).append((q, k, bool(one), round(gain, 1), int((part == 0).sum()), int((part == 1).sum())))
                    if not one:
                        for i in ids:
                            history.apart.add(frozenset((i, now["ids"].get(q))))
                        continue
                group.add(q)
                joined = True
            if not joined:
                break
        whole = grow(np.isin(now_lab, list(group)))
        if whole.sum() > 0:
            r["new"] = as_patch(whole, rgb)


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
