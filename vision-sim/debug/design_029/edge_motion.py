"""Detector v6, part 1: which edges of frame t move, independent of any outline.

Edges: Canny on the noisy frame with thresholds from this frame's noise (scene_merge_toy.
edge_thresholds). For every edge pixel p: its normal n and polarity from the gradient. Map p back to
frame t-1 by the background's motion (camera fitted on the images, cached), and along n look for the
edge of the same polarity in t-1: candidate positions are the local extrema of the directional
derivative within the reach R. delta = the nearest candidate's position (px along n): 0 for an edge that
stays with the background, the edge's own normal motion relative to the background otherwise.
Localisation noise: sqrt(2) * grey noise / slope (two frames).

  python debug/design_029/edge_motion.py world:frame [...]  -> debug/design_029/v6/edges_<world>_f<k>.png
"""

import math
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(ROOT / 'debug/design_027a4'))
import object_check_v1 as V1  # noqa: E402
import object_check_v5 as V5  # noqa: E402
import scene_merge_toy as M  # noqa: E402
from sensors import Inputs  # noqa: E402

OUT = Path(__file__).parent / 'v6'
H_, W_ = 360, 640


RHO_MAX = 10.0  # 1/m: nothing still is closer to the head camera than 0.1 m (declared)


def static_family(fr, d, k, dR=None):
    """Rotation-only source s(0) of every pixel and the change of its source per unit inverse
    distance along its ray (first order), from the camera pose fitted on the images (cached)."""
    P, R = V5.camera(fr.world, k)
    if dR is not None:
        R = R @ dR
    K = d['K']
    v, u = np.mgrid[0:H_, 0:W_].astype(np.float64)
    x, y = (u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1]
    ray = np.stack([x, -y, -np.ones_like(x)], -1) @ R.T
    ray /= np.linalg.norm(ray, axis=-1, keepdims=True)
    Rp, cp = d['cam_mat'][k - 1], d['cam_pos'][k - 1]
    def proj(Xc):
        return K[0, 2] + K[0, 0] * Xc[..., 0] / -Xc[..., 2], K[1, 2] - K[1, 1] * Xc[..., 1] / -Xc[..., 2]
    s0x, s0y = proj(ray @ Rp)
    s1x, s1y = proj((P + ray * 1.0 - cp) @ Rp)  # the point 1 m away (rho = 1)
    return s0x, s0y, s1x - s0x, s1y - s0y


def edge_motion(fr, d, k, reach):
    cur8, prev8 = np.asarray(d['noisy'][k], np.uint8), np.asarray(d['noisy'][k - 1], np.uint8)
    thr = M.edge_thresholds(cur8, prev8)
    soft = cv2.GaussianBlur(cur8, (5, 5), 0)
    edges = np.max([cv2.Canny(soft[..., c], *thr) for c in range(3)], axis=0) > 0
    g1 = cur8.astype(np.float32).mean(2)
    g0 = prev8.astype(np.float32).mean(2)
    gx, gy = cv2.Sobel(g1, cv2.CV_32F, 1, 0) / 8, cv2.Sobel(g1, cv2.CV_32F, 0, 1) / 8
    ys, xs = np.nonzero(edges)
    mag = np.hypot(gx[ys, xs], gy[ys, xs])
    # only edges whose slope would itself pass the peak test below: a weaker edge cannot be found
    # again in frame t-1, and a far-away texture peak would be taken for it
    sig_g0 = fr.sigma / math.sqrt(3)
    keep = mag > 3.29 * sig_g0 * math.sqrt(2) / 0.5
    ys, xs, mag = ys[keep], xs[keep], mag[keep]
    n = np.stack([gx[ys, xs], gy[ys, xs]], 1) / mag[:, None]  # points from dark to bright
    # a still point at inverse distance rho along the pixel's ray comes from s(rho) in frame t-1; s(0) is
    # the rotation-only source (infinitely far), and to first order s(rho) = s(0) + rho * t_disp
    s0x, s0y, t_x, t_y = static_family(fr, d, k)
    qx, qy = s0x[ys, xs], s0y[ys, xs]
    a_n = t_x[ys, xs] * n[:, 0] + t_y[ys, xs] * n[:, 1]  # px of normal motion per unit inverse distance (1/m)
    step = 0.5
    offs = np.arange(-reach, reach + step / 2, step, dtype=np.float32)
    sx = (qx[:, None] + offs[None] * n[:, 0:1]).astype(np.float32)
    sy = (qy[:, None] + offs[None] * n[:, 1:2]).astype(np.float32)
    prof = np.concatenate([cv2.remap(g0, sx[i:i + 20000], sy[i:i + 20000], cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT,
                                     borderValue=np.nan) for i in range(0, len(sx), 20000)], 0) if len(sx) else np.zeros((0, len(offs)), np.float32)
    der = np.diff(prof, axis=1) / step  # along n: an edge of the same polarity is a positive peak
    mid = (offs[1:] + offs[:-1]) / 2
    sig_g = fr.sigma / math.sqrt(3)
    # a peak counts if it is above the derivative's own noise (difference of two samples 0.5 px apart,
    # bilinear: ~ sig_g * sqrt(2) / step) - a stated noise level, not a tuned one
    noise_d = sig_g * math.sqrt(2) / step
    peak = (der[:, 1:-1] > der[:, :-2]) & (der[:, 1:-1] >= der[:, 2:]) & (der[:, 1:-1] > 3.29 * noise_d)
    delta = np.full(len(xs), np.nan, np.float32)
    slope0 = np.full(len(xs), np.nan, np.float32)
    for i in range(len(xs)):
        cand = np.nonzero(peak[i])[0] + 1
        if cand.size == 0:
            continue
        j = cand[np.argmin(np.abs(mid[cand]))]  # nearest to where the background's motion puts it
        if 0 < j < len(mid) - 1:
            y0, y1, y2 = der[i, j - 1], der[i, j], der[i, j + 1]
            den = y0 - 2 * y1 + y2
            frac = 0.5 * (y0 - y2) / den if abs(den) > 1e-6 else 0.0
        else:
            frac = 0.0
        delta[i] = mid[j] + float(np.clip(frac, -1, 1)) * step
        slope0[i] = der[i, j]
    sig_pix = math.sqrt(2) * sig_g / np.maximum(np.minimum(mag, np.nan_to_num(slope0, nan=1e-3)), 1e-3)
    rot_refine_deg = 0.0
    # residual to the nearest still point (any distance from 0.1 m to infinity)
    lo, hi = np.minimum(0, a_n * RHO_MAX), np.maximum(0, a_n * RHO_MAX)
    resid = np.where(delta < lo, delta - lo, np.where(delta > hi, delta - hi, 0.0))
    # model error (camera fit residual, resampling), measured: most edges belong to still things, so the
    # robust spread of their residuals is model error plus pixel noise (pixel part removed in quadrature)
    # measured on edges where distance does not matter (the camera's translation moves them by under
    # half a pixel even at 0.1 m): there delta itself is model error + pixel noise
    ok = np.isfinite(delta) & (np.abs(a_n) * RHO_MAX < 0.5)
    if ok.sum() < 50:
        ok = np.isfinite(resid)
        base = resid
    else:
        base = delta
    mad = float(np.median(np.abs(base[ok] - np.median(base[ok])))) / 0.6745 if ok.sum() > 20 else 0.0
    s_model = math.sqrt(max(mad ** 2 - float(np.median(sig_pix[ok])) ** 2, 0.0)) if ok.sum() > 20 else 0.0
    n_model = int(ok.sum())
    sig_pos = np.sqrt(sig_pix ** 2 + s_model ** 2)
    # log LR 'moves' (uniform over the reach) vs 'still at some distance' (uniform in inverse distance
    # over [0, RHO_MAX], Gaussian localisation): closed form with the normal cdf
    from scipy_free import norm_cdf
    span = np.maximum(np.abs(a_n) * RHO_MAX, 1e-6)
    p_still = (norm_cdf((hi - delta) / sig_pos) - norm_cdf((lo - delta) / sig_pos)) / span
    p_still = np.where(np.abs(a_n) * RHO_MAX < sig_pos, np.exp(-0.5 * (delta / sig_pos) ** 2) / (math.sqrt(2 * math.pi) * sig_pos), p_still)
    llr_move = np.log(1.0 / (2 * reach)) - np.log(np.maximum(p_still, 1e-300))
    return dict(xs=xs, ys=ys, n=n, delta=delta, sig_pos=sig_pos, mag=mag, edges=edges, s_model=s_model, n_model=n_model, rot_refine_deg=rot_refine_deg, a_n=a_n, llr_move=llr_move, resid=resid)


def draw(d, k, em, title):
    img = cv2.cvtColor(np.asarray(d['noisy'][k], np.uint8), cv2.COLOR_RGB2BGR) // 2
    z = em['llr_move']
    for x, y, dl, zz in zip(em['xs'], em['ys'], em['delta'], z):
        if np.isnan(dl):
            img[y, x] = (0, 0, 255)  # no edge found in t-1 near the background's prediction: red
        elif zz <= 0:
            img[y, x] = (160, 160, 160)  # stays with the background: grey
        else:
            img[y, x] = (255, 255, 0)  # moves relative to the background: cyan
    cv2.putText(img, title, (6, 16), 0, 0.45, (255, 255, 255), 1)
    cv2.putText(img, 'cyan: edge moves relative to background  grey: stays  red: no match in previous frame', (6, 350), 0, 0.4, (255, 255, 255), 1)
    return img


def main():
    OUT.mkdir(exist_ok=True)
    for a in sys.argv[1:]:
        world, k = a.split(':')
        k = int(k)
        d = np.load(ROOT / f'data/seq029/{world}_s{V1.SEEDS[world]}.npz')
        inp = Inputs(d, world)
        fr = V5.Frame(inp, world, k)
        fr.world = world
        em = edge_motion(fr, inp, k, reach=40)
        moving = em['llr_move'] > 0
        # evaluation only: which edges belong to the target, its shadow/reflection (no_target control)
        tg = int(d['target_geom'])
        tgt = cv2.dilate(((d['seg_id'][k] == tg) & (d['seg_type'][k] == 5)).astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
        effect = np.abs(d['clean'][k].astype(np.float32) - d['no_target'][k].astype(np.float32)).max(2) > 6
        on_t = tgt[em['ys'], em['xs']]
        on_eff = effect[em['ys'], em['xs']] & ~on_t
        rest = ~on_t & ~on_eff
        f = lambda sel: f'{int((moving & sel).sum())}/{int(sel.sum())}'
        print(f'{world} {k} (rotation refined {em["rot_refine_deg"]:.3f} deg; model error {em["s_model"]:.2f} px from {em["n_model"]} edges): moving edges / all edges - on target {f(on_t)} | on its shadow/reflection {f(on_eff)} | elsewhere {f(rest)} | no match {int(np.isnan(em["delta"]).sum())}')
        cv2.imwrite(str(OUT / f'edges_{world}_f{k}.png'), draw(inp, k, em, f'{world} frame {k}: edge motion relative to the background'))


if __name__ == '__main__':
    main()
