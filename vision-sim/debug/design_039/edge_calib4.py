"""Calibrate edge_vel4 at piece level: still floor pieces (truth only picks them: at least 95 % floor geom, now
and then, away from the target and anything its render touches) judged by analyse_piece. The share it calls
moving is the false-moving rate (aim: 0.001). Also each edge's gap to still, and the worst pieces.
  python debug/design_039/edge_calib4.py data/seq037F11 [every] [max_pieces_per_frame]"""
import glob
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
import edge_regions as ER  # noqa: E402
import importlib  # noqa: E402
EV = importlib.import_module(os.environ.get("EVMOD", "edge_vel4"))  # EVMOD=edge_vel5 for v5

folder = sys.argv[1]
every = int(sys.argv[2]) if len(sys.argv) > 2 else 15
per_frame = int(sys.argv[3]) if len(sys.argv) > 3 else 4
rng = np.random.default_rng(0)
pieces, gaps, worst = [], [], []
for path in sorted(glob.glob(f"{folder}/*.npz")):
    z = np.load(path)
    K = z["K"]
    seg = z["seg_id"]
    ids, cnt = np.unique(seg[:, -40:], return_counts=True)
    floor_id = int(ids[np.argmax(cnt)])
    n0 = len(pieces)
    for f in range(5, len(seg), every):
        R, t = z["flow_R"][f], z["flow_t"][f]
        n, hh = z["sensor_normal"][f - 1], float(z["sensor_height"][f - 1])
        H = K @ (R + np.outer(t, n) / hh) @ np.linalg.inv(K)
        cache = {}
        sn, st, valid, _ = ER._frames(H, z["noisy"][f], z["noisy"][f - 1], cache)
        lab = ER.partition(z["noisy"][f], ER.noise_edges(sn), ER.MIN_TEST)
        if os.environ.get("FLAT", "1") == "1":
            lab = ER.merge_flat(lab, sn, cache["unit"])
        good = (seg[f] == floor_id) & (seg[f - 1] == floor_id)
        for g in (f, f - 1):
            touched = (np.abs(z["clean"][g].astype(np.int16) - z["no_target"][g].astype(np.int16)).max(-1) > 0) | z["target_alone"][g].astype(bool)
            good &= ~(cv2.dilate(touched.astype(np.uint8), np.ones((2 * int(EV.U) + 1,) * 2, np.uint8)) > 0)
        cam = (K, (R, t, z["flow_cov"][f], (n, hh)))
        far = EV.far_floor(K, z["sensor_normal"][f], float(z["sensor_height"][f]), lab.shape) if os.environ.get("FAR", "0") == "1" else None
        qs = [q for q in np.unique(lab) if q > 0 and 300 <= (lab == q).sum() <= 20000 and good[lab == q].mean() >= 0.95]
        rng.shuffle(qs)
        for q in qs[:per_frame]:
            m = lab == q
            ys, xs = np.nonzero(m)
            ss = ER.still_set(cam, H, float(xs.mean()), float(ys.mean()), steps=24)
            sp = EV.densify(*ss) if ss is not None else EV.densify(np.zeros((1, 2)))
            v, rows = EV.analyse_piece(m, sn, st, valid, cache["unit"], sp, verbose=False, far=far, lab=lab, floor=(z["floor_prob"][f].astype(np.float32) if z["floor_prob"].ndim == 3 else None))
            pieces.append(v is not None)
            for r in rows:
                if r.get("kind") != "uncovered" and r["run"].still_cost < 1e8:  # untestable staying: no gap
                    gaps.append(r["gap"])
            if v is not None:
                worst.append((os.path.basename(path)[:-4], f, int(q), int(m.sum()), tuple(np.round(v, 2)), [(r.get("kind", "edge"), r["n"], round(float(r["gap"]), 1), r.get("says")) for r in rows]))
    print(f"{os.path.basename(path):34s} pieces {len(pieces) - n0}, called moving {sum(pieces[n0:])}", flush=True)
pieces = np.array(pieces)
print(f"still floor pieces {len(pieces)}, called moving {pieces.sum()} = {pieces.mean():.4f} (aim 0.001)")
g = np.array(gaps)
print("edge gap to still, quantiles 50/90/99/99.9:", np.round(np.percentile(g, [50, 90, 99, 99.9]), 1), " chi2(1): 0.45/2.71/6.63/10.83")
for w in worst[:30]:
    print("  MOVING:", w)
