"""Tracker flag r8motion (2026-11-16): the slim still / moving judgement (scratchpad sm_fast.py) as the tracker's
moving regions, in place of edge_regions.moving_regions. Per frame:
  pieces (the frame before's kept from the last call), outlines, each piece's motion from its whole-outline matches
  (unique and beyond chance, the chance share pooled over the frame), still by depth (parallax allowed, origin the
  floor piece's observed motion).
Moving pieces (a unique motion, not still) that touch and move alike are one region; "alike" is the tracker's own
rule for things moving together (3 + 0.4 x speed px, tracker._proven_region). Each region dict carries what the
tracker reads: new / old (Patch), flow (its own motion beyond the still hypothesis, px/frame, at its middle), loom 0
(a rigid motion has no growth), object (network), rank (motion evidence -ln p beyond chance plus the network's
log-odds)."""
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
import contour8 as C8  # noqa: E402
import regions8 as R8  # noqa: E402

ER = C8.V7.ER
ME = C8.ME
AL = ME.ALPHA
NR = int(os.environ.get("SF_NR", "4"))
TIMES: list = []  # seconds per call (evaluation only)


class R8Motion:
    def __init__(self):
        self.prev = None
        self.last = None  # (noisy, lab, On) of the frame before

    def step(self, rgb, H, K, camera_step, floor, objects=None):
        """rgb: this frame (as the tracker gets it); H: frame before -> now under the still hypothesis (floor);
        camera_step: (R, t, cov, (normal, height)) behind H; floor: the network's floor probability (or None)."""
        import time
        t0 = time.time()
        then = None if self.prev is None else self.prev[0]
        if then is None or camera_step is None or camera_step[3] is None:
            self.prev = (rgb, None, None)
            self.last = None
            return []
        R, t, _, (nrm, hgt) = camera_step
        cache = {}
        sn, st, valid, _ = ER._frames(H, rgb, then, cache)
        unit = C8.noise_unit(sn, st, valid)
        lab = R8.pieces_fast(rgb, sn, unit)
        if self.prev[1] is not None:
            LT, Ot = self.prev[1], self.prev[2]
        else:
            raw = cv2.GaussianBlur(then, (5, 5), 0).astype(np.float32)
            LT = R8.pieces_fast(then, raw, unit)
            Ot = R8.frame_outlines(LT, raw, unit, AL)
        On = R8.frame_outlines(lab, sn, unit, AL)
        self.prev = (rgb, lab, On)
        T = R8._then_outlines(Ot, H)
        GN = {q: C8.V4.piece_gain(lab == q, sn, st, valid) for q in On}
        TMEMO = {}; TGS = {q: R8.then_targets(o, Ot, H, C8.U, AL, memo=TMEMO) for q, o in On.items()}
        sh = []
        for q, o in On.items():
            sh += R8.chance_share(o, TGS[q], AL, C8.U, gain=GN.get(q), nr=NR, seed=q)
        pch = float(np.mean(sh)) if sh else None
        M = {}
        for q, o in On.items():
            starts = [(0.0, np.zeros(2))] + [(m["w"], m["t"]) for m in R8.match_whole(o, T, C8.U, AL)]
            parts = R8.piece_parts(o, TGS[q], starts, AL, C8.U, gain=GN.get(q), top=8, pch=pch)
            M[q] = parts[0] if parts else None
            if parts:
                # (user, 2026-11-16) another unique part beyond chance: the piece holds two motions (one object's and
                # another's, merged by colour): mixed
                M[q] = dict(parts[0], mixed=any(p_["unique"] for p_ in parts[1:]))
        fp = None if floor is None else np.asarray(floor, np.float32)
        fl = [q for q in M if M[q] is not None and M[q]["unique"] and fp is not None and float(fp[lab == q].mean()) > 0.5]
        g0 = M[max(fl, key=lambda q: M[q]["n"])] if fl else None
        Kf, Rf, tf = np.asarray(K, float), np.asarray(R, float), np.asarray(t, float)
        moving, still = [], []
        for q, m in M.items():
            if m is None or not m["unique"]:
                continue
            if R8.still_by_depth(On[q], m, Kf, Rf, tf, np.asarray(nrm, float), float(hgt), H, AL, g0=g0)[0]:
                if not m.get("mixed"):
                    still.append(q)  # a mixed piece is not called still (its other part moves): unknown
                continue
            moving.append(q)
        self.last = dict(lab=lab, On=On, M=M, moving=moving, still=still, g0=g0)  # (evaluation / drawing only)
        out = self._regions(lab, On, M, moving, rgb, objects)
        TIMES.append(time.time() - t0)
        return out

    @staticmethod
    def _evidence(o, m, pch):
        """-ln of the chance of explaining this many of the piece's points by chance (binomial upper tail)."""
        n_all = int(o["ok"].sum())
        p = R8._binom_tail(int(m["n"]), max(n_all, 1), float(m.get("pch") or pch or 0.5))
        return float(-np.log(max(p, 1e-300)))

    def _regions(self, lab, On, M, moving, rgb, objects):
        if not moving:
            return []
        from edge_regions import as_patch  # late: it builds on the tracker module

        cen = {q: np.array(np.nonzero(lab == q)[::-1], float).mean(1) for q in moving}

        def motion_at(m, c):
            # displacement of point c (now) under the piece's rigid motion, read back: c - (where it came from)
            Ri = np.array([[np.cos(m["w"]), np.sin(m["w"])], [-np.sin(m["w"]), np.cos(m["w"])]])
            return c - (c - m["t"]) @ Ri.T

        sub = np.where(np.isin(lab, moving), lab, 0)
        pairs = R8.adjacent_pairs(sub, min_area=1)
        parent = {q: q for q in moving}

        def find(a):
            while parent[a] != a:
                parent[a] = parent[parent[a]]
                a = parent[a]
            return a

        for a, b in pairs:
            if a not in parent or b not in parent:
                continue
            c = (cen[a] + cen[b]) / 2
            va, vb = motion_at(M[a], c), motion_at(M[b], c)
            sp = max(np.hypot(*va), np.hypot(*vb))
            if np.hypot(*(va - vb)) <= 3 + 0.4 * sp:
                parent[find(a)] = find(b)
        groups = {}
        for q in moving:
            groups.setdefault(find(q), []).append(q)
        out = []
        for members in groups.values():
            mask = np.isin(lab, members)
            if mask.sum() < 30:
                continue
            area = {q: int((lab == q).sum()) for q in members}
            c = np.array(np.nonzero(mask)[::-1], float).mean(1)
            flow = sum(area[q] * motion_at(M[q], c) for q in members) / sum(area.values())
            ev = sum(self._evidence(On[q], M[q], None) for q in members)
            thing = 1.0 if objects is None else float(np.asarray(objects)[mask].mean())
            th = float(np.clip(thing, 0.01, 0.99))
            patch = as_patch(mask, rgb)
            out.append(dict(new=patch, old=patch, flow=flow, shift=flow, loom=0.0, object=thing, rim=1.0, total=1.0, all=1.0,
                            move=float(np.hypot(*flow)), left=1.0, joined=True, members=len(members), z=ev, rank=ev + float(np.log(th / (1 - th)))))
        return sorted(out, key=lambda r: -r["rank"])  # waitbest reads the first as the likeliest (as layer_regions)


def trim_still(regions, last, rgb, min_px):
    """(flag r8trim, user 2026-11-16) each region less the pixels of pieces judged still here (a unique motion, beyond
    chance, a still thing's at some depth); pieces not judged (unknown) stay. A region left with fewer than min_px is
    kept whole. -> number of pixels removed per region"""
    if last is None or not last["still"] or not regions:
        return []
    from edge_regions import as_patch  # late: it builds on the tracker module

    stillmask = np.isin(last["lab"], last["still"])
    out = []
    for r in regions:
        p = r["new"]
        x, y, w, h = p.box
        full = np.zeros(stillmask.shape, bool)
        full[y:y + h, x:x + w] = p.mask
        cut = full & stillmask
        n = int(cut.sum())
        if n == 0 or int((full & ~cut).sum()) < min_px:
            out.append(0)
            continue
        r["new"] = as_patch(full & ~cut, rgb)
        r["trimmed"] = n
        out.append(n)
    return out
