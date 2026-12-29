"""How small a motion edge_vel4 can measure: on still floor edges (truth only picks them, as edge_calib4), each
edge's least claimed motion d_e = the smallest r such that some velocity within r of a still shift (camera
error profiled out) explains the edge within chance (CHI(1) of its best). A still edge should claim 0; what it
claims beyond is the method's own error, systematic part included. Its 99.9 % quantile is the smallest motion
that is not the method's error: x_data (user, 2026-11-10: x was 1 px for fear sub-pixel motion is not measured
right; shrink it if the data allow).
  python debug/design_039/edge_xdata.py data/seq037F11 [every] [pieces_per_frame]"""
import glob
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
import edge_regions as ER  # noqa: E402
import edge_vel4 as EV  # noqa: E402

folder = sys.argv[1]
every = int(sys.argv[2]) if len(sys.argv) > 2 else 30
per_frame = int(sys.argv[3]) if len(sys.argv) > 3 else 3
R_MAX = 5.0
rng = np.random.default_rng(0)
D, WHERE, DIST, STATE = [], [], [], []


def claimed(run, sp, smin, v):
    """Smallest r (px) with still_gap(STILL_PX = r) <= CHI(1): bisection on [0, R_MAX]. Staying and the edge's own
    best compared at the best's widening, as edge_vel4 does."""
    def gap(r):
        EV.STILL_PX = r
        return run.still_gap(*sp, smin=smin, wref=v)
    if gap(0.0) <= EV.CHI(1):
        return 0.0
    if gap(R_MAX) > EV.CHI(1):
        return R_MAX
    lo, hi = 0.0, R_MAX
    while hi - lo > 0.02:
        mid = (lo + hi) / 2
        lo, hi = (lo, mid) if gap(mid) <= EV.CHI(1) else (mid, hi)
    return hi


for path in sorted(glob.glob(f"{folder}/*.npz")):
    z = np.load(path)
    K = z["K"]
    seg = z["seg_id"]
    ids, cnt = np.unique(seg[:, -40:], return_counts=True)
    floor_id = int(ids[np.argmax(cnt)])
    n0 = len(D)
    for f in range(5, len(seg), every):
        R, t = z["flow_R"][f], z["flow_t"][f]
        n, hh = z["sensor_normal"][f - 1], float(z["sensor_height"][f - 1])
        H = K @ (R + np.outer(t, n) / hh) @ np.linalg.inv(K)
        cache = {}
        sn, st, valid, _ = ER._frames(H, z["noisy"][f], z["noisy"][f - 1], cache)
        lab = ER.partition(z["noisy"][f], ER.noise_edges(sn), ER.MIN_TEST)
        good = (seg[f] == floor_id) & (seg[f - 1] == floor_id)
        for g in (f, f - 1):
            touched = (np.abs(z["clean"][g].astype(np.int16) - z["no_target"][g].astype(np.int16)).max(-1) > 0) | z["target_alone"][g].astype(bool)
            good &= ~(cv2.dilate(touched.astype(np.uint8), np.ones((2 * int(EV.U) + 1,) * 2, np.uint8)) > 0)
        cam = (K, (R, t, z["flow_cov"][f], (n, hh)))
        far = EV.far_floor(K, z["sensor_normal"][f], float(z["sensor_height"][f]), lab.shape)
        qs = [q for q in np.unique(lab) if q > 0 and 300 <= (lab == q).sum() <= 20000 and good[lab == q].mean() >= 0.95]
        rng.shuffle(qs)
        for q in qs[:per_frame]:
            m = lab == q
            ys, xs = np.nonzero(m)
            ss = ER.still_set(cam, H, float(xs.mean()), float(ys.mean()), steps=24)
            sp = EV.densify(*ss) if ss is not None else EV.densify(np.zeros((1, 2)))
            gain = EV.piece_gain(m, sn, st, valid)
            for pts, nr, clear, sig_t, reach in EV.outline(m, EV.tensor(sn)):
                h, w = m.shape
                inb = (pts[:, 0] > EV.U + EV.R_IN + 2) & (pts[:, 0] < w - EV.U - EV.R_IN - 3) & (pts[:, 1] > EV.U + EV.R_IN + 2) & (pts[:, 1] < h - EV.U - EV.R_IN - 3)
                us, chi, inf = EV.point_costs(pts, nr, sn, st, valid, cache["unit"], gain)
                pi_ = np.clip(np.round(pts).astype(int), 0, [w - 1, h - 1])
                runs, _ = EV.edges(us, chi, nr, inb & clear & inf, sig_t, pts, reach)
                for mem, run in runs:
                    v, _, _ = run.best()
                    smin = EV.psearch(lambda X: run.exact(X, wref=v), v)[1]
                    d = claimed(run, sp, smin, v)
                    D.append(d)
                    cpt = pts[mem].mean(0)
                    r_ = np.linalg.inv(K) @ np.array([cpt[0], cpt[1], 1.0])
                    s_ = float(z["sensor_normal"][f] @ r_)
                    DIST.append(float(z["sensor_height"][f]) / s_ * np.linalg.norm(r_) if s_ > 1e-9 else np.inf)
                    _, _, inf_ = run.best()
                    A_ = run.hessian(v)
                    STATE.append(int(np.linalg.eigvalsh(A_)[0] > 1.0))  # both directions fixed to under a pixel
                    WHERE.append((os.path.basename(path)[:-4], f, int(q), tuple(np.round(pts[mem].mean(0)).astype(int)), len(mem), round(d, 2)))
    print(f"{os.path.basename(path):34s} edges {len(D) - n0}", flush=True)
D = np.array(D)
print(f"still floor edges {len(D)}; claimed motion d_e quantiles 50/90/99/99.9/max:", np.round(np.percentile(D, [50, 90, 99, 99.9, 100]), 2))
print("share of edges claiming at least 0.25/0.5/1/2 px:", [round(float((D >= a).mean()), 4) for a in (0.25, 0.5, 1, 2)])
DIST, STATE = np.array(DIST), np.array(STATE)
for lo, hi in [(0, 1), (1, 2), (2, 3.3), (3.3, 6), (6, np.inf), (np.inf, np.inf)]:
    k = (DIST >= lo) & (DIST < hi) if np.isfinite(hi) else ((DIST >= lo) & np.isfinite(DIST) if np.isfinite(lo) else ~np.isfinite(DIST))
    if k.sum():
        print(f"floor distance {lo}-{hi} m: {k.sum()} edges, claimed motion 99 %/max {np.percentile(D[k], 99):.2f}/{D[k].max():.2f} px, both directions fixed {STATE[k].mean():.2f}")
for i in np.argsort(-D)[:15]:
    print("  largest:", WHERE[i])
