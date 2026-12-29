"""Detector v2: v1 plus (a) the width of an outline's edge transition measured from the image, and
(b) shadows explained by physical evidence only (no network):

  floor memory  the floor as seen in past frames (frames k-30..k-1, carried to frame k by the floor
                plane and the camera poses), per pixel median: a moving shadow darkens a floor point
                in only a few of them, so the median is the unshadowed floor
  shadow        I = F * rho: the floor's own texture and colour, darker by one smooth factor rho < 1
                for all three channels (the light that is missing is the same for every channel)
  object        I = A: its own appearance, smooth, any colour (uniform prior over chromaticity)
  -> log Bayes factor shadow : object for a region. On a textured floor the floor texture showing
     through decides; on a plain floor the colour (a shadow keeps the floor's colour mix, an object's
     colour is free) and the brightness ratio do.

Only robot inputs (sensors.Inputs). Truth only for drawing the white outline and the scores.

  python debug/design_029/object_check_v2.py world:frame [...]  -> debug/design_029/v2/*.png
"""

import math
import sys
from pathlib import Path
from statistics import NormalDist

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(ROOT / 'debug/design_027a4'))
import object_check_v1 as V1  # noqa: E402
from measure_effects import floor_warp  # noqa: E402
from sensors import Inputs  # noqa: E402

OUT = Path(__file__).parent / 'v2'
MEMORY = 30  # past frames for the floor memory: 2 s at 15 fps (declared; sensitivity to be reported)


def rim_width(cur, mask, sigma_n):
    """How far from the outline pixels are still blends of the two sides, from the image itself.
    Brightness profile across the outline (pixels binned by signed distance); a blurred step of
    contrast D with Gaussian spread s has peak slope D / (s sqrt(2 pi)), so s = D / (slope sqrt(2 pi)).
    A pixel at distance d holds a share Phi(-d/s) of the other side; it stops mattering when that
    share times D is below the pixel noise: d = s * Phi^-1(1 - sigma_n / D)."""
    grey = cur.mean(2)
    m8 = mask.astype(np.uint8)
    din = cv2.distanceTransform(m8, cv2.DIST_L2, 3)
    dout = cv2.distanceTransform(1 - m8, cv2.DIST_L2, 3)
    sd = np.where(mask, -din + 0.5, dout - 0.5)
    prof = []
    for d in range(-6, 7):
        sel = (sd >= d - 0.5) & (sd < d + 0.5)
        prof.append(float(grey[sel].mean()) if sel.sum() > 5 else np.nan)
    prof = np.array(prof)
    if np.isnan(prof).any():
        return 1
    D = abs(prof[-1] - prof[0])
    slope = np.abs(np.diff(prof)).max()
    if D < 3 * sigma_n or slope <= 0:
        return 1  # no contrast to measure the transition by: the 2x render gives at least 1 px
    s = D / (slope * math.sqrt(2 * math.pi))
    share = min(0.999, 1 - sigma_n / D)
    return max(1, int(math.ceil(s * NormalDist().inv_cdf(share))))


def floor_memory(d, k):
    """Median of past frames carried onto frame k by the floor plane (z = 0) and the camera poses
    from the robot's kinematics. NaN where no past frame saw the floor point."""
    stack = []
    cur = d['noisy'][k].astype(np.float32)
    for j in range(max(0, k - MEMORY), k):
        w, inside = floor_warp(d['noisy'][j].astype(np.float32), d['K'], d['cam_pos'][j], d['cam_mat'][j],
                               d['cam_pos'][k], d['cam_mat'][k], 0.0)
        w[~inside | (w[..., 0] < 0)] = np.nan
        # the light may have changed since (a pulsing lamp): bring the past view to this frame's light
        # level by one global gain, the median ratio over the floor points both see
        ok = np.isfinite(w[..., 0]) & (w.mean(2) > 5)
        if ok.sum() > 100:
            w = w * float(np.median(cur[ok].mean(1) / w[ok].mean(1)))
        stack.append(w)
    if not stack:
        return None, 0
    st = np.stack(stack)
    med = np.nanmedian(st, 0)
    # A memory is only valid where the past views agree: a surface that is not the floor (a wall, a
    # box face) is carried wrongly by the floor plane once the camera moves, and its views scatter.
    # Robust spread (MAD) against the pixel noise, with its sampling error at the design's alpha.
    n = np.sum(np.isfinite(st[..., 0]), 0)
    mad = np.nanmedian(np.abs(st - med[None]), 0).mean(-1) / 0.6745
    sigma_n = float(np.nanmedian(mad))  # most of the floor is still: its spread is the noise
    bound = sigma_n * (1 + 3.29 * np.sqrt(1.0 / (2 * np.maximum(n - 1, 1))))
    med[(mad > bound) | (n < 3)] = np.nan
    return med, len(stack)


def shadow_vs_object(cur, mem, n_mem, region, sigma_n):
    """log Bayes factor 'shadow on the floor' : 'an object' for a region. > 0: shadow."""
    ok = region & np.isfinite(mem[..., 0])
    n = int(ok.sum())
    if n < 20:
        return None
    I = cur[ok]
    F = np.maximum(mem[ok], 1.0)
    # shadow: one factor for all channels, smooth over the region (fitted per pixel from the grey
    # ratio, smoothed at the edge transition scale)
    rho_img = np.zeros(cur.shape[:2], np.float32)
    rho_img[ok] = I.mean(1) / F.mean(1)
    wgt = cv2.GaussianBlur(ok.astype(np.float32), (0, 0), 2.0)
    rho_s = cv2.GaussianBlur(rho_img, (0, 0), 2.0) / np.maximum(wgt, 1e-6)
    rho = np.clip(rho_s[ok], 0.0, 1.0)  # light can only be missing
    eS = I - F * rho[:, None]
    # object: its own smooth appearance, per channel
    A = np.stack([cv2.GaussianBlur(np.where(ok, cur[..., c], 0).astype(np.float32), (0, 0), 2.0) / np.maximum(wgt, 1e-6)
                  for c in range(3)], -1)[ok]
    eO = I - A
    var_mem = sigma_n ** 2 * math.pi / (2 * max(n_mem, 1))  # noise of a median of n_mem frames
    vS = sigma_n ** 2 + var_mem * rho[:, None] ** 2
    vO = sigma_n ** 2
    ll_fit = float((-0.5 * eS ** 2 / vS - 0.5 * np.log(vS)).sum() - (-0.5 * eO ** 2 / vO - 0.5 * math.log(vO)).sum())
    # colour: the object pays for its colour mix (uniform over a 0.5 x 0.5 chromaticity square, 028),
    # the shadow's colour mix is predicted by the floor's
    chroma = lambda X: (X[:, :2] + 1) / (X.sum(1, keepdims=True) + 3)
    cI, cF = chroma(I).mean(0), chroma(F).mean(0)
    s_c = sigma_n / max(float(I.sum(1).mean()), 1.0) / math.sqrt(max(1.0, n / 3.9 ** 2))
    var_c = 2 * s_c ** 2 + 0.005 ** 2  # + the tint of ambient light in a shadow (declared, as 028)
    ll_colour = float(-0.5 * ((cI - cF) ** 2).sum() / var_c - math.log(2 * math.pi * var_c) + math.log(0.25))
    # the fit term counts every pixel; neighbouring pixels share the smoothing, so one independent
    # sample per (2 sigma_smooth)^2 ~ 16 px for both models alike: scale the fit term accordingly
    n_eff_scale = 1.0 / 16.0
    # is it darker at all? rho against 1, in units of its standard error (noise of I and of the
    # memory, over the region's independent samples)
    se = math.sqrt(float(np.mean(vS[:, 0] / F.mean(1) ** 2)) / max(1.0, n / 16.0))
    darker = (1.0 - float(np.median(rho))) / max(se, 1e-6)
    return ll_fit * n_eff_scale + ll_colour, ll_fit * n_eff_scale, ll_colour, float(np.median(rho)), darker


def check(d, k, mask_prev, mask_cur, mem=None, n_mem=0):
    """v1's object check with the measured rim, and every left-out region also tested as a shadow
    of this object on the floor (then it is explained, not left out)."""
    sigma_guess = 3.0
    rim = rim_width(d['noisy'][k].astype(np.float32), mask_cur, sigma_guess)
    V1.RIM_PX[0] = rim
    res = V1.check(d, k, mask_prev, mask_cur)
    res['rim'] = rim
    res['shadow_px'] = 0
    res['remembered_px'] = 0
    if mem is not None and res['outside_with'].any():
        lab = V1.REGIONS(d['noisy'][k], d, k)
        cur = d['noisy'][k].astype(np.float32)
        keep = np.zeros_like(res['outside_with'])
        for r in np.unique(lab[res['outside_with']]):
            part = res['outside_with'] & (lab == r)
            bf = shadow_vs_object(cur, mem, n_mem, part, res['sigma'])
            if bf is not None and bf[0] > 0:
                # the floor memory explains it: a shadow if darker beyond noise (3.29 se: the design's
                # alpha two-sided), otherwise just the background as remembered
                if bf[4] > 3.29:
                    res['shadow_px'] += int(part.sum())
                else:
                    res['remembered_px'] += int(part.sum())
            else:
                keep |= part
        res['out_e'] = float(res['llr'][keep].sum())
        res['out_px'] = int(keep.sum())
        res['outside_with'] = keep
    return res


def panel(d, k, mask, res, truth, title, verdict_extra=None):
    img = cv2.cvtColor(d['noisy'][k], cv2.COLOR_RGB2BGR).copy()
    o = img.copy()
    o[res['outside_with']] = (255, 255, 0)
    o[res['inside_still']] = (0, 128, 255)
    img = cv2.addWeighted(o, 0.6, img, 0.4, 0)
    for m, col in ((truth, (255, 255, 255)), (mask, (255, 0, 255))):
        cs, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(img, cs, -1, col, 1)
    ys, xs = np.nonzero(truth | mask)
    r = int(max(np.ptp(ys), np.ptp(xs)) * 0.8) + 30
    cy, cx = int(ys.mean()), int(xs.mean())
    crop = img[max(0, cy - r):cy + r, max(0, cx - r):cx + r]
    crop = cv2.resize(crop, (380, 300), interpolation=cv2.INTER_NEAREST)
    head = np.zeros((86, 380, 3), np.uint8)
    cover = (mask & truth).sum() / max(1, truth.sum())
    extra = (mask & ~truth).sum() / max(1, mask.sum())
    if verdict_extra is not None:
        verdict, vcol = verdict_extra
    elif res['out_px'] == 0 and res['in_px'] == 0:
        verdict, vcol = 'DETECTOR: PASS - explained as one object', (80, 255, 80)
    else:
        parts = []
        if res['out_px']:
            parts.append(f'left out {res["out_px"]} px moving with it')
        if res['in_px']:
            parts.append(f'took in {res["in_px"]} px staying with bg')
        verdict, vcol = 'DETECTOR: FAIL - ' + ', '.join(parts), (80, 80, 255)
    lines = [(title, (255, 255, 255)), (verdict, vcol),
             (f'  evidence: left out {res["out_e"]:.0f}, took in {res["in_e"]:.0f} nats; edge rim {res["rim"]} px', (200, 200, 200)),
             (f'  explained: its shadow {res["shadow_px"]} px, background as remembered {res["remembered_px"]} px', (200, 200, 200)),
             (f'truth (scoring only): cover {cover:.2f}  extra {extra:.2f}', (160, 160, 160))]
    for i, (s, col) in enumerate(lines):
        cv2.putText(head, s, (4, 14 + 16 * i), 0, 0.36, col, 1)
    return np.vstack([head, crop])


def main():
    OUT.mkdir(exist_ok=True)
    want = {}
    for a in sys.argv[1:]:
        w, k = a.split(':')
        want.setdefault(w, []).append(int(k))
    for world, ks in want.items():
        d = np.load(ROOT / f'data/seq029/{world}_s{V1.SEEDS[world]}.npz')  # truth: drawing and scores only
        inp = Inputs(d, world)
        tg = int(d['target_geom'])
        for k in ks:
            truth = [(d['seg_id'][j] == tg) & (d['seg_type'][j] == 5) for j in (k - 1, k)]
            mem, n_mem = floor_memory(inp, k)
            rows = []
            for name, masks in (('tracker outline', [d['tracker_mask'][k - 1], d['tracker_mask'][k]]), ('true outline', truth)):
                if masks[0].sum() < 10 or masks[1].sum() < 10:
                    print(world, k, name, 'no outline in one of the two frames')
                    continue
                res = check(inp, k, masks[0], masks[1], mem, n_mem)
                # is the outlined thing itself a shadow on the floor?
                bf = shadow_vs_object(inp['noisy'][k].astype(np.float32), mem, n_mem, masks[1], res['sigma'])
                extra = None
                if bf is not None and bf[0] > 0 and bf[4] > 3.29:
                    extra = (f'DETECTOR: FAIL - this outline is a SHADOW on the floor (log BF {bf[0]:.0f})', (80, 80, 255))
                bf_s = 'n/a' if bf is None else f'{bf[0]:.0f} (fit {bf[1]:.0f}, colour {bf[2]:.0f}, rho {bf[3]:.2f}, darker {bf[4]:.0f} se)'
                print(f'{world} {k} {name:15s}: left-out {res["out_e"]:7.0f} nats {res["out_px"]:5d} px | inside-bg {res["in_e"]:7.0f} | own shadow {res["shadow_px"]:4d} px, remembered bg {res["remembered_px"]:4d} px | rim {res["rim"]} | outline-is-shadow BF {bf_s}', flush=True)
                rows.append(panel(inp, k, masks[1], res, truth[1], f'{world} f{k}: {name}', extra))
            if rows:
                cv2.imwrite(str(OUT / f'{world}_f{k}.png'), np.hstack([np.pad(r, ((0, 0), (0, 6), (0, 0))) for r in rows]))


if __name__ == '__main__':
    main()
