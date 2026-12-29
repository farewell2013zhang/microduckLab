"""Boundary-position error of edge_vel5 measured on still floor edges (truth only picks them, as edge_calib4).
At each edge's best still motion, each outline point's then-crossing residual delta against the error the model
predicts (var_then + var_now). If the model were right, delta^2 / var ~ chi2(1). Fit a floor s0^2 (systematic
part: warp resampling, light, soft edges) and a factor a: delta^2 ~ a var + s0^2, from the data.
Also: residual against the fractional slide along the edge (rounding to whole lines).
  python debug/design_039/edge_bcalib.py data/seq037F11 [every] [pieces_per_frame]"""
import glob
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
import edge_regions as ER  # noqa: E402
import edge_vel5 as V5  # noqa: E402

folder = sys.argv[1]
every = int(sys.argv[2]) if len(sys.argv) > 2 else 30
per_frame = int(sys.argv[3]) if len(sys.argv) > 3 else 3
rng = np.random.default_rng(0)
DEL, VAR, FR, VN, EDGE_ID = [], [], [], [], []


def per_point(e, v):
    """Nearest then-crossing residual per point at translation v (as Edge._boundary, without the cap)."""
    d = e._disp(e.P, v[None], None, None)
    u = (d * e.Nrm[None]).sum(-1)[0]
    tau = (d * e.Tg[None]).sum(-1)[0]
    ti = np.clip(np.round(tau - e.taus[0]).astype(int), 0, len(e.taus) - 1)
    cand = e.then_pos[ti, np.arange(len(e.P))]
    cvar = e.then_var[ti, np.arange(len(e.P))]
    target = e.s_now - u
    dd = cand - target[:, None]
    k = np.nanargmin(np.where(np.isfinite(dd), np.abs(dd), np.inf), 1)
    i = np.arange(len(e.P))
    return dd[i, k], cvar[i, k], tau - e.taus[ti], e.v_now


n_e = 0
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
        cam = (K, (R, t, z["flow_cov"][f], (n, hh)))
        qs = [q for q in np.unique(lab) if q > 0 and 300 <= (lab == q).sum() <= 20000 and good[lab == q].mean() >= 0.95]
        rng.shuffle(qs)
        for q in qs[:per_frame]:
            m = lab == q
            ys, xs = np.nonzero(m)
            ss = ER.still_set(cam, H, float(xs.mean()), float(ys.mean()), steps=24)
            sp = V5.densify(*ss) if ss is not None else V5.densify(np.zeros((1, 2)))
            gain = V5.V4.piece_gain(m, sn, st, valid)
            built, _ = V5.build_edges(m, sn, st, valid, cache["unit"], gain, *m.shape)
            for b in built:
                e = b["edge"]
                e.still_gap(*sp, smin=b["misfit"])
                dl, vr, fr, vn = per_point(e, e.still_best)
                ok = e.b_ok & np.isfinite(dl)
                DEL.append(dl[ok]); VAR.append(vr[ok] + vn[ok]); FR.append(fr[ok]); EDGE_ID.append(np.full(ok.sum(), n_e))
                n_e += 1
    print(os.path.basename(path), "edges so far", n_e, flush=True)
D, V, F, E = map(np.concatenate, (DEL, VAR, FR, EDGE_ID))
np.savez(os.environ.get("OUT", "bcalib.npz"), D=D, V=V, F=F, E=E)
r2 = D**2 / V
print(f"points {len(D)}, edges {n_e}")
print("delta^2/var quantiles 50/90/99 (chi2(1): 0.45/2.71/6.63):", np.round(np.percentile(r2, [50, 90, 99]), 2))
print("|delta| px quantiles 50/90/99:", np.round(np.percentile(np.abs(D), [50, 90, 99]), 3), " predicted sd median", round(float(np.sqrt(np.median(V))), 3))
for lo, hi in [(0, 0.001), (0.001, 0.01), (0.01, 0.05), (0.05, 0.2), (0.2, 10)]:
    k = (V >= lo) & (V < hi)
    if k.sum() > 20:
        print(f"  predicted var {lo}-{hi}: {k.sum()} pts, mean delta^2 {np.mean(D[k]**2):.4f}, mean var {np.mean(V[k]):.4f}")
for lo, hi in [(0, 0.15), (0.15, 0.3), (0.3, 0.5)]:
    k = (np.abs(F) >= lo) & (np.abs(F) < hi)
    print(f"  slide fraction {lo}-{hi}: {k.sum()} pts, mean delta^2 {np.mean(D[k]**2):.4f}")
# per-edge mean offset (correlated along the edge) vs within-edge spread
mu = np.bincount(E, D) / np.maximum(np.bincount(E), 1)
cnt = np.bincount(E)
print(f"per-edge mean offset: sd {np.std(mu[cnt >= 5]):.3f} px over {int((cnt >= 5).sum())} edges; within-edge sd {np.std(D - mu[E]):.3f} px")
