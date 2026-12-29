"""Step 1: complete SAM 2's mask with what it left out of the same object, by three cues together.

For SAM 2's mask M (frame k) and each colour region R next to it (Canny regions with thresholds from
this frame's noise, scene_merge_toy.regions; within the object's own radius of M; not floor):
  depth   log LR 'continuous with M' vs 'a jump': the depth step across their shared border (median
          relative inverse depth a few px on each side), Gaussian with M's own depth roughness vs
          uniform over the frame's depth range
  motion  log LR 'moves with M' vs 'stays with the background': RAFT flow of R's pixels against M's
          translation (median of M's flow) and the background's (camera fitted on the images),
          error = flow residual spread measured on the background, counted per independent sample
  colour  log LR 'same colour mix as M' vs 'any': chromaticity means, noise of the means
R joins M when the sum > 0 (prior 1/2): no single cue decides. Floor (the linear inverse-depth plane
over the pixels whose rays meet the floor) never joins: shadows and reflections lie on it.
Only robot inputs (images, kinematic camera, cached camera fit, RAFT, depth); truth only scores.

  python debug/design_032/complete_three_cues.py world [world ...]
"""

import math
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
for p in ('debug/design_032', 'debug/design_029', 'debug/design_027a4'):
    sys.path.insert(0, str(ROOT / p))
import depth_complete_check as DCC  # noqa: E402
import object_check_v1 as V1  # noqa: E402
import object_check_v4 as V4  # noqa: E402
import object_check_v5 as V5  # noqa: E402
import scene_merge_toy as M_  # noqa: E402
from sensors import Inputs  # noqa: E402


def chroma(rgb, m):
    px = rgb[m].astype(np.float64) + 1
    return (px[:, :2] / px.sum(1, keepdims=True)).mean(0), px.sum(1).mean()


SAVE = '--save' in sys.argv
SAVE_DIR = ROOT / 'samples/design_032/remaining_failures'


def save_failure(world, k, rgb, Mk, out, t, D=None, cues=()):
    """Crop around the target: the frame, SAM 2's mask, the completed mask; white = true outline."""
    SAVE_DIR.mkdir(parents=True, exist_ok=True)
    def sc(m):
        return (m & t).sum() / t.sum(), (m & ~t).sum() / max(1, m.sum())
    ys, xs = np.nonzero(t | Mk | out)
    half = int(max(np.ptp(ys), np.ptp(xs)) * 0.7) + 25
    cy, cx = int(ys.mean()), int(xs.mean())
    y0, y1, x0, x1 = max(0, cy - half), min(360, cy + half), max(0, cx - half), min(640, cx + half)
    base = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    cs, _ = cv2.findContours(t.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    tiles = []
    panels = [('frame', None), ('SAM 2 alone', Mk), ('SAM 2 + three cues', out)]
    if D is not None:
        panels.append(('depth (network, upright; brighter = nearer)', 'depth'))
    for title, m in panels:
        img = base.copy()
        if isinstance(m, str):
            z = D[y0:y1, x0:x1]
            zz = np.clip(255 * (D - z.min()) / max(float(np.ptp(z)), 1e-6), 0, 255).astype(np.uint8)
            img = cv2.applyColorMap(zz, cv2.COLORMAP_VIRIDIS)
            m = None
        elif m is not None:
            o = img.copy()
            o[m & t] = (255, 255, 0)        # cyan: chosen and right
            o[m & ~t] = (0, 0, 255)         # red: chosen but not the target
            o[~m & t] = (255, 0, 255)       # magenta: target but not chosen
            img = cv2.addWeighted(o, 0.55, img, 0.45, 0)
        cv2.drawContours(img, cs, -1, (255, 255, 255), 1)
        crop = img[y0:y1, x0:x1]
        s_ = 300 / max(crop.shape[:2])
        crop = cv2.resize(crop, (int(crop.shape[1] * s_), int(crop.shape[0] * s_)), interpolation=cv2.INTER_NEAREST)
        canvas = np.zeros((300, 300, 3), np.uint8)
        canvas[:crop.shape[0], :crop.shape[1]] = crop
        head = np.zeros((36, 300, 3), np.uint8)
        cv2.putText(head, f'{world} f{k}: {title}', (4, 14), 0, 0.4, (255, 255, 255), 1)
        if m is not None:
            c, e = sc(m)
            cv2.putText(head, f'cover {c:.2f}  extra {e:.2f}', (4, 30), 0, 0.4, (200, 200, 200), 1)
        tiles.append(np.vstack([head, canvas]))
    W = 300 * len(tiles)
    lines = ['white line: true outline   cyan: right   red: chosen, not the target   magenta: target, not chosen',
             'candidate regions next to SAM 2\'s mask (px, inside the true target?): log LR depth + motion + colour = sum -> joined?']
    for c in sorted(cues, key=lambda c: -c['px'])[:8]:
        lines.append(f"  {c['px']:5d} px ({100 * c['true']:.0f}% target): depth {c['d']:+7.1f}  motion {c['m']:+7.1f}  colour {c['c']:+7.1f}  = {c['d'] + c['m'] + c['c']:+7.1f} -> {'JOINED' if c['joined'] else 'no'}")
    leg = np.zeros((10 + 16 * len(lines), W, 3), np.uint8)
    for i, t_ in enumerate(lines):
        cv2.putText(leg, t_, (4, 14 + 16 * i), 0, 0.38, (220, 220, 220), 1)
    cv2.imwrite(str(SAVE_DIR / f'{world}_f{k:03d}.png'), np.vstack([np.hstack(tiles), leg]))


def evaluate(world):
    d = np.load(ROOT / f'data/seq029/{world}_s{V1.SEEDS[world]}.npz')
    inp = Inputs(d, world)
    Dall = np.load(ROOT / f'data/seq029/depth_{world}.npy')
    S = np.load(ROOT / f'debug/design_031/sam2_{world}.npz')['masks']
    rf = np.load(ROOT / f'data/seq029/raft_{world}.npz')
    tg = int(d['target_geom'])
    K = d['K']
    V, U = np.mgrid[0:360, 0:640].astype(np.float64)
    stats = dict(n=0, sam_ok=0, new_ok=0, better=0, worse=0)
    for k in range(1, Dall.shape[0]):
        t = (d['seg_id'][k] == tg) & (d['seg_type'][k] == 5)
        Mk = S[k]
        if t.sum() <= 50 or Mk.sum() < 30:
            continue
        rgb = d['noisy'][k]
        D = Dall[k].astype(np.float64)
        # floor
        R = inp['cam_mat'][k]
        x, y = (U - K[0, 2]) / K[0, 0], (V - K[1, 2]) / K[1, 1]
        rz = (np.stack([x, -y, -np.ones_like(x)], -1) @ R.T)[..., 2]
        floor = DCC.floor_mask(D, rz < 0)
        # motion: flow sources, background sources, flow error measured on the background
        back = rf['back'][k].astype(np.float64)
        fx, fy = U + back[0], V + back[1]
        P, Rf = V5.camera(world, k)
        bsx, bsy = V4.bg_source(inp, k, P, Rf)
        rbx, rby = fx - bsx, fy - bsy
        bgpx = ~cv2.dilate(Mk.astype(np.uint8), np.ones((25, 25), np.uint8)).astype(bool) & np.isfinite(rbx)
        s_f = math.sqrt(float(np.median((rbx[bgpx] ** 2 + rby[bgpx] ** 2))) / 1.386) + 0.05
        A_f = V4.independent_area(rbx, bgpx)
        mdx, mdy = float(np.median((fx - U)[Mk])), float(np.median((fy - V)[Mk]))
        # depth roughness of M and the frame's range
        din = cv2.distanceTransform(Mk.astype(np.uint8), cv2.DIST_L2, 3)
        inner = Mk & (din >= 3)
        s_d = 1.4826 * float(np.median(np.abs(D[inner] - np.median(D[inner])))) + 1e-6 if inner.sum() > 20 else 1e-3
        rng_d = max(float(np.ptp(D)), 1e-6)
        sigma = float(np.median(np.abs(rgb.astype(np.float32)[1:] - rgb.astype(np.float32)[:-1]))) / 0.6745 / math.sqrt(2)
        cM, bM = chroma(rgb, Mk)
        # candidate regions
        lab = M_.regions(rgb, M_.edge_thresholds(rgb, d['noisy'][k - 1]))
        radius = math.sqrt(Mk.sum() / math.pi)
        dout = cv2.distanceTransform((~Mk).astype(np.uint8), cv2.DIST_L2, 3)
        ring = (~Mk) & (dout <= 2)
        near = (~Mk) & (dout <= radius)
        out = Mk.copy()
        cues = []
        for r in np.unique(lab[ring]):
            Rr = (lab == r) & ~Mk
            if not (Rr & ring).any() or (Rr & ~near).sum() > Rr.sum() / 2 or (Rr & floor).sum() > Rr.sum() / 2:
                continue
            # depth step across the shared border
            border_R = Rr & (dout <= 4)
            border_M = Mk & (din <= 4) & (cv2.dilate(Rr.astype(np.uint8), np.ones((9, 9), np.uint8)).astype(bool))
            if border_R.sum() < 5 or border_M.sum() < 5:
                continue
            step = float(np.median(D[border_R]) - np.median(D[border_M]))
            l_depth = (-0.5 * (step / s_d) ** 2 - math.log(math.sqrt(2 * math.pi) * s_d)) - (-math.log(rng_d))
            # motion
            ok = Rr & np.isfinite(fx)
            n_eff = max(ok.sum() / A_f, 1.0)
            e_o = ((fx - U - mdx) ** 2 + (fy - V - mdy) ** 2)[ok]
            e_b = (rbx ** 2 + rby ** 2)[ok]
            l_motion = float((e_b - e_o).sum()) / (2 * s_f ** 2) / A_f
            # colour
            cR, bR = chroma(rgb, Rr)
            sc = sigma / max(min(bM, bR), 1) / math.sqrt(max(min(Rr.sum(), Mk.sum()) / 3.9 ** 2, 1)) * math.sqrt(2) + 0.005
            l_colour = (-0.5 * float(((cR - cM) ** 2).sum()) / sc ** 2 - math.log(2 * math.pi * sc ** 2)) + math.log(0.25)
            joined = l_depth + l_motion + l_colour > 0
            cues.append(dict(px=int(Rr.sum()), true=float((Rr & t).sum() / max(Rr.sum(), 1)), d=l_depth, m=l_motion, c=l_colour, joined=joined))
            if joined:
                out |= Rr
        def ok_(m):
            return (m & t).sum() / t.sum() >= 0.9 and (m & ~t).sum() / max(1, m.sum()) <= 0.1
        a, b = ok_(Mk), ok_(out)
        if SAVE and not b:
            save_failure(world, k, rgb, Mk, out, t, D, cues)
        stats['n'] += 1
        stats['sam_ok'] += a
        stats['new_ok'] += b
        stats['better'] += (not a) and b
        stats['worse'] += a and (not b)
    print(f"{world:22s} frames {stats['n']}: SAM 2 alone ok {stats['sam_ok']}, with three cues ok {stats['new_ok']} (fixed {stats['better']}, broke {stats['worse']})", flush=True)


if __name__ == '__main__':
    for w in [a for a in sys.argv[1:] if not a.startswith('--')]:
        evaluate(w)
