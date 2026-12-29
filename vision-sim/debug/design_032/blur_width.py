"""Calibration (truth used only to measure a property of the networks, declared): how far from an object's
outline do RAFT flow and the depth network still carry the object's value on the outside, and the
outside's value on the inside? Per distance d from the true outline: share of pixels whose flow is closer
to the object's motion than to the background's (outside), and the depth's position between the object's
and the background's level (outside: 0 = background value, 1 = object value)."""
import math, sys
from pathlib import Path
import cv2, numpy as np
ROOT = Path(__file__).resolve().parents[2]
for p in ('debug/design_032', 'debug/design_029', 'debug/design_027a4'):
    sys.path.insert(0, str(ROOT / p))
import object_check_v1 as V1, object_check_v4 as V4, object_check_v5 as V5
import complete_three_cues as C
from sensors import Inputs
V, U = np.mgrid[0:360, 0:640].astype(np.float64)
DS = np.arange(1, 13)
for world in ['wood_fast', 'walker_on_wood', 'pulsing_light_wood', 'tile_fast', 'carpet_rolling']:
    d = np.load(ROOT / f'data/seq029/{world}_s{V1.SEEDS[world]}.npz'); inp = Inputs(d, world)
    rf = np.load(ROOT / f'data/seq029/raft_{world}.npz'); Dall = np.load(ROOT / f'data/seq029/depth_{world}.npy')
    tg = int(d['target_geom']); fo = {x: [] for x in DS}; fi = {x: [] for x in DS}; do_ = {x: [] for x in DS}
    for k in range(5, Dall.shape[0], 6):
        t = (d['seg_id'][k] == tg) & (d['seg_type'][k] == 5)
        if t.sum() < 400: continue
        other = (d['seg_type'][k] == 5) & ~t & (d['seg_id'][k] != 0)   # other objects out of the 'outside' sample (geom 0 = floor)
        back = rf['back'][k].astype(np.float64); fx, fy = U + back[0], V + back[1]
        P, Rf = V5.camera(world, k); bsx, bsy = V4.bg_source(inp, k, P, Rf)
        rbx, rby = fx - bsx, fy - bsy
        bgpx = ~cv2.dilate(t.astype(np.uint8), np.ones((25, 25), np.uint8)).astype(bool) & np.isfinite(rbx)
        s_f = math.sqrt(float(np.median(rbx[bgpx] ** 2 + rby[bgpx] ** 2)) / 1.386) + 0.05
        A_f = V4.independent_area(rbx, bgpx)
        inner = t & (cv2.distanceTransform(t.astype(np.uint8), cv2.DIST_L2, 3) > 12)
        if inner.sum() < 100: continue
        px, py = C.mask_motion(fx, fy, U, V, inner, s_f, A_f)
        sep = np.hypot(px - bsx, py - bsy)
        eo = np.hypot(fx - px, fy - py); eb = np.hypot(fx - bsx, fy - bsy)
        dout = cv2.distanceTransform((~t).astype(np.uint8), cv2.DIST_L2, 3)
        din = cv2.distanceTransform(t.astype(np.uint8), cv2.DIST_L2, 3)
        D = Dall[k].astype(np.float64)
        dobj = np.median(D[inner]); far = (~t) & ~other & (dout > 15) & (dout < 25); dbg = np.median(D[far])
        okm = np.isfinite(fx) & (sep > 3 * s_f)   # only where object and background motion differ clearly
        for x in DS:
            ro = (~t) & ~other & (np.abs(dout - x) < 0.5) & okm
            ri = t & (np.abs(din - x) < 0.5) & okm
            if ro.sum() > 10: fo[x].append(float((eo[ro] < eb[ro]).mean()))
            if ri.sum() > 10: fi[x].append(float((eb[ri] < eo[ri]).mean()))
            rd = (~t) & ~other & (np.abs(dout - x) < 0.5)
            if abs(dobj - dbg) > 0.1 * np.ptp(D) and rd.sum() > 10: do_[x].append(float(np.median((D[rd] - dbg) / (dobj - dbg))))
    print(world)
    print('  d px            ' + ' '.join(f'{x:5d}' for x in DS))
    print('  flow out->obj   ' + ' '.join(f'{np.mean(fo[x]) if fo[x] else np.nan:5.2f}' for x in DS))
    print('  flow in ->bg    ' + ' '.join(f'{np.mean(fi[x]) if fi[x] else np.nan:5.2f}' for x in DS))
    print('  depth out level ' + ' '.join(f'{np.median(do_[x]) if do_[x] else np.nan:5.2f}' for x in DS), flush=True)
