"""Cues for joining two touching pieces into one surface (user, 2026-11-11), with the truth's answer for each
pair (truth only labels: same geom = one surface), to calibrate each cue's evidence and test their joint use.
Per pair (a, b): flat = largest cell chi across the contact (ER.boundary_contrast), None when untested;
spread = whole-piece colour difference over the pieces' own pixel spread (texture and light gradients
included); contact = the contact's length (px); thin = the smaller piece's width (2 x its deepest inside
point); walled = share of the smaller piece's outline (contact aside) on strong boundaries with others;
cont = the contact lies on the straight extension of a strong edge of either piece.
  python debug/design_039/merge_cues.py data/seq037F11 out.npz [every]"""
import glob
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
import edge_regions as ER  # noqa: E402
import motion_evidence as ME  # noqa: E402

folder, out = sys.argv[1], sys.argv[2]
every = int(sys.argv[3]) if len(sys.argv) > 3 else 15
LIM = ME.chi2_level(ME.ALPHA, 3)
K3 = np.ones((3, 3), np.uint8)


def straight_extension(strong, contact):
    """Does the contact lie on the straight extension of a strong edge? Strong boundary pixels within
    3 FLAT_CELL of the contact, a line fitted to them (straight: rms off the line at most 1 px, as a corner's
    CORNER_CUT); the contact's pixels within the blur's reach (3 px) of the line, beyond the strong run."""
    cy, cx = np.nonzero(contact)
    sy, sx = np.nonzero(strong)
    if len(cy) == 0 or len(sy) < 8:
        return False
    c = np.array([cx.mean(), cy.mean()])
    d = np.hypot(sx - c[0], sy - c[1])
    k = d <= 3 * ER.FLAT_CELL
    if k.sum() < 8:
        return False
    P = np.stack([sx[k], sy[k]], 1).astype(float)
    m = P.mean(0)
    _, sv, vt = np.linalg.svd(P - m, full_matrices=False)
    rms = sv[1] / np.sqrt(len(P))
    if rms > 1.0:
        return False
    t, nrm = vt[0], vt[1]
    Q = np.stack([cx, cy], 1) - m
    off = np.abs(Q @ nrm)
    along = Q @ t
    s_lo, s_hi = ((P - m) @ t).min(), ((P - m) @ t).max()
    beyond = (along < s_lo - 1) | (along > s_hi + 1)
    return bool(np.median(off) <= 3.0 and beyond.mean() > 0.5)


rows = []
for path in sorted(glob.glob(f"{folder}/*.npz")):
    z = np.load(path)
    K = z["K"]
    n0 = len(rows)
    for f in range(5, len(z["noisy"]), every):
        R, t = z["flow_R"][f], z["flow_t"][f]
        n, hh = z["sensor_normal"][f - 1], float(z["sensor_height"][f - 1])
        H = K @ (R + np.outer(t, n) / hh) @ np.linalg.inv(K)
        cache = {}
        sn, st, valid, _ = ER._frames(H, z["noisy"][f], z["noisy"][f - 1], cache)
        lab = ER.partition(z["noisy"][f], ER.noise_edges(sn), ER.MIN_TEST)
        chi = ER.boundary_contrast(lab, sn, cache["unit"])
        sid = z["seg_id"][f]
        tg = z["target_alone"][f].astype(bool)
        ids = [int(q) for q in np.unique(lab) if q > 0]
        info = {}
        for q in ids:
            m = lab == q
            v, c = np.unique(sid[m], return_counts=True)
            dt = cv2.distanceTransform(np.pad(m.astype(np.uint8), 1), cv2.DIST_L2, 5)[1:-1, 1:-1]
            info[q] = dict(m=m, n=int(m.sum()), geom=int(v[np.argmax(c)]), pure=float(c.max() / m.sum()), mu=sn[m].mean(0), var=sn[m].var(0) + cache["unit"] / 2, width=2 * float(dt.max()), near=cv2.dilate(m.astype(np.uint8), K3, iterations=2) > 0, tg=float(tg[m].mean()))
        strong_pairs = {p for p, c in chi.items() if c is not None and c > LIM}
        for (a, b), c in chi.items():
            A, B = info[a], info[b]
            if min(A["pure"], B["pure"]) < 0.9:
                continue  # truth unclear for this pair
            contact = A["near"] & B["near"]
            clen = int((contact & (A["m"] | B["m"] | (lab == -1))).sum()) / 2.0
            s = A if A["n"] <= B["n"] else B
            sq = a if s is A else b
            other = b if sq == a else a
            ring = s["near"] & ~s["m"]
            on_strong = np.zeros_like(ring)
            for (x, y) in strong_pairs:
                if sq in (x, y):
                    on_strong |= info[y if x == sq else x]["near"] & s["near"]
            rest = ring & ~contact
            walled = float((on_strong & rest).sum() / max(rest.sum(), 1))
            strong_a = np.zeros_like(ring)
            for (x, y) in strong_pairs:
                for q in (a, b):
                    if q in (x, y):
                        strong_a |= info[q]["near"] & info[y if x == q else x]["near"]
            cont = straight_extension(strong_a & ~contact, contact)
            spread = float((((A["mu"] - B["mu"]) ** 2) / (A["var"] + B["var"])).sum())
            rows.append((os.path.basename(path)[:-4], f, a, b, -1.0 if c is None else c, spread, clen, s["width"], walled, cont, int(A["geom"] == B["geom"]), max(A["tg"], B["tg"]) >= 0.5 and min(A["tg"], B["tg"]) < 0.2, A["n"], B["n"]))
    print(f"{os.path.basename(path):34s} pairs {len(rows) - n0}", flush=True)
names = ["scene", "f", "a", "b", "flat", "spread", "contact", "thin", "walled", "cont", "same", "tgcross", "na", "nb"]
np.savez(out, **{k: np.array([r[i] for r in rows]) for i, k in enumerate(names)})
print("pairs", len(rows))
