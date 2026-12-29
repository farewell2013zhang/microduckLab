"""Calibration (truth only to measure the networks' error rates, declared): how often is a network's
value far off its model? Floor depth: share of true floor pixels near objects (<= 30 px) whose inverse
depth is > 3 spreads off the floor-plane fit. Flow: share of true static-background pixels whose flow is
> 3 spreads off the camera's prediction (a 2-D Gaussian alone gives exp(-4.5) = 1.1 %)."""
import math, sys
from pathlib import Path
import cv2, numpy as np
ROOT = Path(__file__).resolve().parents[2]
for p in ('debug/design_033', 'debug/design_032', 'debug/design_029', 'debug/design_027a4'):
    sys.path.insert(0, str(ROOT / p))
import object_check_v1 as V1, object_check_v4 as V4, object_check_v5 as V5
import complete_v3 as C3
from sensors import Inputs
V, U = np.mgrid[0:360, 0:640].astype(np.float64)
tot = {}
for world in V1.SEEDS:
    d = np.load(ROOT / f'data/seq029/{world}_s{V1.SEEDS[world]}.npz'); inp = Inputs(d, world)
    rf = np.load(ROOT / f'data/seq029/raft_{world}.npz'); Dall = np.load(ROOT / f'data/seq029/depth_{world}.npy')
    K = d['K']; fl = []; fo = []
    for k in range(3, Dall.shape[0], 8):
        D = Dall[k].astype(np.float64)
        Rc = inp['cam_mat'][k]
        x, y = (U - K[0, 2]) / K[0, 0], (V - K[1, 2]) / K[1, 1]
        rz = (np.stack([x, -y, -np.ones_like(x)], -1) @ Rc.T)[..., 2]
        fpred, s_fl, _ = C3.floor_fit(D, rz < 0)
        objs = d['seg_id'][k] != 0
        near = (d['seg_id'][k] == 0) & cv2.dilate(objs.astype(np.uint8), np.ones((61, 61), np.uint8)).astype(bool) & (rz < 0)
        if fpred is not None and near.sum() > 100:
            fl.append(float((np.abs(D - fpred)[near] > 3 * s_fl).mean()))
        back = rf['back'][k].astype(np.float64); fx, fy = U + back[0], V + back[1]
        P, Rf = V5.camera(world, k); bsx, bsy = V4.bg_source(inp, k, P, Rf)
        r2 = (fx - bsx) ** 2 + (fy - bsy) ** 2
        tg = int(d['target_geom'])
        stat = (d['seg_id'][k] != tg) & np.isfinite(r2)   # the target is the only mover in these runs
        moving = cv2.dilate((d['seg_id'][k] == tg).astype(np.uint8), np.ones((25, 25), np.uint8)).astype(bool)
        bg = stat & ~moving
        s_f = math.sqrt(float(np.median(r2[bg])) / 1.386) + 0.05
        fo.append(float((r2[bg] > 9 * s_f ** 2).mean()))
    print(f'{world:22s} floor-depth outliers {np.mean(fl):.4f} (max {np.max(fl):.4f}) | flow outliers {np.mean(fo):.4f} (max {np.max(fo):.4f})', flush=True)
    tot.setdefault('fl', []).extend(fl); tot.setdefault('fo', []).extend(fo)
print(f'ALL floor-depth {np.mean(tot["fl"]):.4f}  flow {np.mean(tot["fo"]):.4f}')
