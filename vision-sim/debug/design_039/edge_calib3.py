"""Calibrate edge_vel3 on still edges: floor-to-floor outline runs (truth only picks them: the floor geom on
both sides then and now, away from the target and from anything its render touches). For each run, the gap
between the still set's best and its own best (chi units). With the noise model right, gap follows chi^2 with
up to 2 dof; its 99.9 % quantile against chi2(1)'s gives EDGE_TAIL^2.
  python debug/design_039/edge_calib3.py data/seq037F11 [every]"""
import glob, os, sys
import cv2
import numpy as np
sys.path.insert(0, os.path.dirname(__file__)); sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
os.environ["EDGE_TAIL"] = "1.0"  # growth at the noise model's own chance level while calibrating
import edge_vel3 as EV
import edge_regions as ER

folder = sys.argv[1]; every = int(sys.argv[2]) if len(sys.argv) > 2 else 15
G, WHERE = [], []
for path in sorted(glob.glob(f"{folder}/*.npz")):
    z = np.load(path); K = z["K"]; seg = z["seg_id"]
    ids, cnt = np.unique(seg[:, -40:], return_counts=True); floor_id = int(ids[np.argmax(cnt)])
    g0 = len(G)
    for f in range(5, len(seg), every):
        R, t = z["flow_R"][f], z["flow_t"][f]; n, hh = z["sensor_normal"][f - 1], float(z["sensor_height"][f - 1])
        H = K @ (R + np.outer(t, n) / hh) @ np.linalg.inv(K)
        cache = {}
        sn, st, valid, _ = ER._frames(H, z["noisy"][f], z["noisy"][f - 1], cache)
        lab = ER.partition(z["noisy"][f], ER.noise_edges(sn), ER.MIN_TEST)
        good = (seg[f] == floor_id) & (seg[f - 1] == floor_id)
        for g in (f, f - 1):
            touched = (np.abs(z["clean"][g].astype(np.int16) - z["no_target"][g].astype(np.int16)).max(-1) > 0) | z["target_alone"][g].astype(bool)
            good &= ~(cv2.dilate(touched.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0)
        good = cv2.erode(good.astype(np.uint8), np.ones((2 * EV.R_IN + 5,) * 2, np.uint8)) > 0
        cam = (K, (R, t, z["flow_cov"][f], (n, hh)))
        h, w = lab.shape
        for q in np.unique(lab):
            m = lab == q
            if q <= 0 or m.sum() < 300 or (seg[f][m] == floor_id).mean() < 0.95:
                continue
            for pts, nr, clear in EV.outline(m):
                pi = np.clip(np.round(pts).astype(int), 0, [w - 1, h - 1])
                inb = (pts[:, 0] > EV.U + EV.R_IN + 2) & (pts[:, 0] < w - EV.U - EV.R_IN - 3) & (pts[:, 1] > EV.U + EV.R_IN + 2) & (pts[:, 1] < h - EV.U - EV.R_IN - 3)
                sel = inb & clear & good[pi[:, 1], pi[:, 0]]
                if sel.sum() < EV.MIN_EDGE:
                    continue
                us, chi, informative = EV.point_costs(pts, nr, sn, st, valid, cache["unit"])
                runs, _ = EV.edges(us, chi, nr, sel & informative)
                for mem, run in runs:
                    v, smin, _ = run.best()
                    ss = ER.still_set(cam, H, float(pts[mem, 0].mean()), float(pts[mem, 1].mean()), steps=24)
                    sp = EV.densify(*ss) if ss is not None else EV.densify(np.zeros((1, 2)))
                    gap = run.still_gap(*sp)
                    sp = sp[0]
                    G.append((gap, len(mem), smin, EV.CHI(EV.eff(len(mem)))))
                    WHERE.append((os.path.basename(path)[:-4], f, *np.round(pts[mem].mean(0)).astype(int), round(float(np.degrees(np.ptp(np.unwrap(np.arctan2(nr[mem,1], nr[mem,0])))))), tuple(np.round(v, 2)), float(np.hypot(*(sp.max(0) - sp.min(0))))))
    print(f"{os.path.basename(path):30s} runs {len(G) - g0}", flush=True)
G = np.array(G)
gap = G[:, 0]
print("runs", len(G))
print("gap quantiles 50/90/99/99.9:", np.round(np.percentile(gap, [50, 90, 99, 99.9]), 1), " chi2(1): 0.45/2.71/6.63/10.83, chi2(2): 1.39/4.61/9.21/13.82")
print("EDGE_TAIL (99.9 % gap / chi2_1(0.999)) ->", round(float(np.sqrt(np.percentile(gap, 99.9) / EV.CHI(1))), 2))
fit = G[:, 2] / G[:, 3]
print("growth misfit / its allowed: quantiles 50/90/99:", np.round(np.percentile(fit, [50, 90, 99]), 2))
by_world = {}
for i in np.where(gap > 36)[0]:
    by_world[WHERE[i][0]] = by_world.get(WHERE[i][0], 0) + 1
print("runs with gap > 36 by world:", by_world)
import collections
print("their still-set span (px) quantiles:", np.round(np.percentile([WHERE[i][-1] for i in np.where(gap > 36)[0]], [10, 50, 90]), 2), " all runs:", np.round(np.percentile([w_[-1] for w_ in WHERE], [10, 50, 90]), 2))
print("their normals turn (deg) median:", np.median([WHERE[i][4] for i in np.where(gap > 36)[0]]), " all:", np.median([w_[4] for w_ in WHERE]))
print("their |v| quantiles:", np.round(np.percentile([np.hypot(*WHERE[i][5]) for i in np.where(gap > 36)[0]], [10, 50, 90]), 2), " all:", np.round(np.percentile([np.hypot(*w_[5]) for w_ in WHERE], [10, 50, 90]), 2))
for i in np.argsort(-gap)[:25]:
    print("  worst", WHERE[i], "gap %.1f n %d" % (gap[i], G[i, 1]))
