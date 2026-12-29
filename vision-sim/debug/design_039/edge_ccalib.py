"""Corner position error on still floor corners (truth only picks the pieces, as edge_calib4): each outline
corner apex of a still floor piece, its Foerstner point now and then (then read at the same place: still floor,
the floor homography already applied). r = x_now - x_then; chi_unit = r^T (A_now^-1 + A_then^-1)^-1 r, which is
chi2(2) times 1/s2 if the model's form is right. Prints s2 from the median, and the tail with it.
  python debug/design_039/edge_ccalib.py data/seq037F11 [every] [pieces_per_frame]"""
import glob
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
import edge_corner as EC  # noqa: E402
import edge_regions as ER  # noqa: E402
import edge_vel5 as V5  # noqa: E402

folder = sys.argv[1]
every = int(sys.argv[2]) if len(sys.argv) > 2 else 30
per_frame = int(sys.argv[3]) if len(sys.argv) > 3 else 3
rng = np.random.default_rng(0)
CH, RR, LAM, UNIT, RV, SV = [], [], [], [], [], []
for path in sorted(glob.glob(f"{folder}/*.npz")):
    z = np.load(path)
    K = z["K"]
    seg = z["seg_id"]
    ids, cnt = np.unique(seg[:, -40:], return_counts=True)
    floor_id = int(ids[np.argmax(cnt)])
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
            good &= ~(cv2.dilate(touched.astype(np.uint8), np.ones((2 * int(V5.U) + 1,) * 2, np.uint8)) > 0)
        qs = [q for q in np.unique(lab) if q > 0 and 300 <= (lab == q).sum() <= 20000 and good[lab == q].mean() >= 0.95]
        rng.shuffle(qs)
        Mn, Mt = EC.maps(sn), EC.maps(st)
        vwin = EC.window_valid(valid)
        h, w = lab.shape
        for q in qs[:per_frame]:
            m = lab == q
            for pts, nr, clear, sig_t, reach in V5.V4.outline(m, V5.V4.tensor(sn)):
                segs = V5.segments(len(pts), reach[:, 3], reach[:, 4] > 0)
                if len(segs) < 2:
                    continue
                ap = np.array([pts[a % len(pts)] for a, _ in segs])
                ok = (ap[:, 0] > 10) & (ap[:, 0] < w - 11) & (ap[:, 1] > 10) & (ap[:, 1] < h - 11)
                ok &= vwin[np.round(ap[:, 1]).astype(int), np.round(ap[:, 0]).astype(int)] > 0
                ap = ap[ok]
                if not len(ap):
                    continue
                xn, An = EC.read(Mn, ap)
                xt, At = EC.read(Mt, ap)
                r = xn - xt
                S = np.linalg.inv(An) + np.linalg.inv(At)
                CH += list(np.einsum("mi,mij,mj->m", r, np.linalg.inv(S), r))
                RR += list(np.hypot(*r.T)); RV += list(r); SV += list(S)
                LAM += list(np.linalg.eigvalsh(An)[:, 0])
                UNIT += [cache["unit"]] * len(ap)
    print(os.path.basename(path), "corners so far", len(CH), flush=True)
CH, RR, LAM, UNIT = map(np.array, (CH, RR, LAM, UNIT))
np.savez(os.environ.get("OUT", "ccalib.npz"), CH=CH, RR=RR, LAM=LAM, UNIT=UNIT, RV=np.array(RV), SV=np.array(SV))
s2 = np.median(CH) / 1.386
print(f"corners {len(CH)}; s2 (median / chi2(2) median) = {s2:.3g}; per unit noise: {np.median(CH / UNIT) / 1.386:.3g} x unit")
print("chi/s2 quantiles 50/90/99/99.9 (chi2(2): 1.39/4.61/9.21/13.8):", np.round(np.percentile(CH / s2, [50, 90, 99, 99.9]), 2))
print("|r| px quantiles 50/90/99:", np.round(np.percentile(RR, [50, 90, 99]), 3))
for lo, hi in [(0, 1e3), (1e3, 1e4), (1e4, 1e5), (1e5, 1e9)]:
    k = (LAM >= lo) & (LAM < hi)
    if k.sum() > 10:
        print(f"  cornerness (smaller eigenvalue) {lo:.0e}-{hi:.0e}: {k.sum()} corners, chi/s2 50/99 {np.round(np.percentile(CH[k] / s2, [50, 99]), 2)}, |r| 50/99 {np.round(np.percentile(RR[k], [50, 99]), 3)}")
