"""Calibrate edge_vel2's per-point normal shifts on still edges: floor-to-floor outline points (truth: the
floor geom on both sides) must show 0 beyond the camera (H carries the floor plane exactly). Truth is used
only to pick these points. Prints the spread of u/sd (should be 1) by length scale.
  python debug/design_039/edge_calib.py data/seq037F11 [every]"""
import glob, os, sys
import cv2
import numpy as np
sys.path.insert(0, os.path.dirname(__file__)); sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
import edge_vel2 as EV
import edge_regions as ER

folder = sys.argv[1]; every = int(sys.argv[2]) if len(sys.argv) > 2 else 15
Z, UA, SD = [], [], []
EDGES = []
WHERE = []
for path in sorted(glob.glob(f"{folder}/*.npz")):
    z = np.load(path); K = z["K"]; seg = z["seg_id"]
    ids, cnt = np.unique(seg[:, -40:], return_counts=True); floor_id = int(ids[np.argmax(cnt)])
    zs = []
    for f in range(5, len(seg), every):
        R, t = z["flow_R"][f], z["flow_t"][f]; n, hh = z["sensor_normal"][f - 1], float(z["sensor_height"][f - 1])
        H = K @ (R + np.outer(t, n) / hh) @ np.linalg.inv(K)
        cache = {}
        sn, st, valid, _ = ER._frames(H, z["noisy"][f], z["noisy"][f - 1], cache)
        lab = ER.partition(z["noisy"][f], ER.noise_edges(sn), ER.MIN_TEST)
        fl = seg[f] == floor_id; fl_then = seg[f - 1] == floor_id
        # the target's own shadow and reflection move with it: not still floor (truth: the render without it)
        for g in (f, f - 1):
            # any difference at all: the renders are noise-free, and a faint reflection still moves (plain_crossing
            # f15: the ball's reflection 1-3 levels deep, measured moving 5-10 px)
            touched = (np.abs(z["clean"][g].astype(np.int16) - z["no_target"][g].astype(np.int16)).max(-1) > 0) | z["target_alone"][g].astype(bool)
            touched = cv2.dilate(touched.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
            fl &= ~touched; fl_then &= ~touched
        import cv2
        fl_both = cv2.erode((fl & fl_then).astype(np.uint8), np.ones((2 * (EV.R_IN + int(EV.U)) + 1,) * 2, np.uint8)) > 0  # floor all round, then and now
        h, w = lab.shape
        for q in np.unique(lab):
            m = lab == q
            if q <= 0 or m.sum() < 300 or fl[m].mean() < 0.95:
                continue
            for pts, nr in EV.outline(m):
                pi = np.round(pts).astype(int)
                inb = (pi[:, 0] > EV.U + EV.R_IN + 2) & (pi[:, 0] < w - EV.U - EV.R_IN - 3) & (pi[:, 1] > EV.U + EV.R_IN + 2) & (pi[:, 1] < h - EV.U - EV.R_IN - 3)
                sel = inb & EV.straight_enough(nr)
                sel[inb] &= fl_both[pi[inb, 1], pi[inb, 0]]
                if sel.sum() < 8:
                    continue
                u, var = EV.point_costs(pts, nr, sn, st, valid, cache["unit"])
                if os.environ.get("CAMCOV"):
                    ss = ER.still_set((K, (R, t, z["flow_cov"][f], (n, hh))), H, float(pts[:, 0].mean()), float(pts[:, 1].mean()), steps=24)
                    if ss is not None:
                        cc = ss[1][int(np.argmin(np.linalg.norm(ss[0], axis=1)))]
                        var = var + np.einsum("ij,jk,ik->i", nr, cc, nr)
                # edge level: runs among the selected points; their normal shift along the mean normal
                vv = np.where(sel, var, np.inf)
                runs, _ = EV.edges(u, vv, nr)
                for idx, mem in runs:
                    okm = np.isfinite(vv[mem])
                    if okm.sum() < EV.MIN_EDGE:
                        continue
                    v_e, A_e, _ = EV.fit(nr[mem][okm], u[mem][okm], vv[mem][okm])
                    nm = nr[mem][okm].mean(0); nm /= np.linalg.norm(nm)
                    cov = np.linalg.inv(A_e + 1e-8 * np.eye(2))
                    # a still point may lie at any depth (a still thing's reflection lies beyond the floor and slides
                    # by its parallax: plain_crossing f15, the pillar's reflection as the head turned): the
                    # distance from the still set's span along the normal
                    ss = ER.still_set((K, (R, t, z["flow_cov"][f], (n, hh))), H, float(pts[mem, 0].mean()), float(pts[mem, 1].mean()), steps=24)
                    if ss is not None:
                        pr = ss[0] @ nm
                        un = float(nm @ v_e)
                        gap = un - pr.max() if un > pr.max() else un - pr.min() if un < pr.min() else 0.0
                        v_e = v_e * 0 + nm * gap  # only its normal component is read below
                    EDGES.append((float(nm @ v_e), float(np.sqrt(nm @ cov @ nm)), int(okm.sum()))); WHERE.append((os.path.basename(path), f, *np.round(pts[mem].mean(0)).astype(int), float(np.degrees(np.arctan2(nm[1], nm[0])))))
                ok = sel & np.isfinite(var)
                zs += list(u[ok] / np.sqrt(var[ok])); UA += list(u[ok]); SD += list(np.sqrt(var[ok]))
    zs = np.array(zs)
    if len(zs):
        ua = np.array(UA[-len(zs):]); big = np.abs(zs) > 3.29
        print("   outliers |u| percentiles 10/50/90:", np.round(np.percentile(np.abs(ua[big]), [10, 50, 90]), 2) if big.any() else "-")
        print(f"{os.path.basename(path):30s} points {len(zs):6d}  |z| median {np.median(np.abs(zs)):8.2f} (1 for N(0,1): 0.67)  share |z|>3.3: {np.mean(np.abs(zs) > 3.29):.3f}", flush=True)
    Z += list(zs)
Z, UA, SD = map(np.array, (Z, UA, SD))
print("ALL points", len(Z), "median |z|", np.median(np.abs(Z)), "-> sd scale x", np.median(np.abs(Z)) / 0.6745)
print("median sd (px)", np.median(SD), " median |u| (px)", np.median(np.abs(UA)), " 99th |u|", np.percentile(np.abs(UA), 99))

E = np.array(EDGES)
if len(E):
    ze = E[:, 0] / E[:, 1]
    print("edges", len(E), "median |z|", np.median(np.abs(ze)), "share |z|>3.3", np.mean(np.abs(ze) > 3.29))
    print("edge |u| median", np.median(np.abs(E[:, 0])), "edge sd median", np.median(E[:, 1]), "99th |u|", np.percentile(np.abs(E[:, 0]), 99))
    # systematic part shared by an edge's points: sigma_sys with median(u^2/(sd^2+s^2)) = 0.4549
    lo, hi = 0.0, 5.0
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if np.median(E[:, 0] ** 2 / (E[:, 1] ** 2 + mid ** 2)) > 0.4549:
            lo = mid
        else:
            hi = mid
    print("sigma_sys (px) per edge:", round(hi, 3))
    zs2 = np.abs(E[:, 0]) / np.sqrt(E[:, 1] ** 2 + hi ** 2)
    print("with sigma_sys: |z| quantiles 90/99/99.9:", np.round(np.percentile(zs2, [90, 99, 99.9]), 2), " (normal: 1.64/2.58/3.29)")
    np.save(os.path.join(os.path.dirname(__file__), "edge_calib_z.npy"), np.c_[E, zs2])
    worst = np.argsort(-zs2)[:25]
    for i in worst:
        print("  worst", WHERE[i], "u %.2f sd %.3f n %d z %.1f" % (E[i, 0], E[i, 1], E[i, 2], zs2[i]))
