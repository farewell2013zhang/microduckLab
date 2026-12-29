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
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from frame_size import HEIGHT as IMG_H, WIDTH as IMG_W  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
for p in ('debug/design_032', 'debug/design_029', 'debug/design_027a4'):
    sys.path.insert(0, str(ROOT / p))
import depth_complete_check as DCC  # noqa: E402
import object_check_v1 as V1  # noqa: E402
import object_check_v4 as V4  # noqa: E402
import object_check_v5 as V5  # noqa: E402
import scene_merge_toy as M_  # noqa: E402
from sensors import Inputs  # noqa: E402


def mask_motion(fx, fy, U, V, Mk, s_f, A_f):
    """Where each pixel came from if it moves with the mask: translation or affine (BIC), fitted robustly
    (Huber) on the mask's own flow; returns the predicted source maps."""
    ok = Mk & np.isfinite(fx)
    u, v = U[ok], V[ok]
    tx, ty = fx[ok] - u, fy[ok] - v
    uc, vc = u.mean(), v.mean()
    n_eff = max(ok.sum() / A_f, 2)
    best = None
    for affine in (False, True):
        X = np.stack([np.ones_like(u), u - uc, v - vc], 1) if affine else np.ones((len(u), 1))
        cx = np.linalg.lstsq(X, tx, rcond=None)[0]
        cy = np.linalg.lstsq(X, ty, rcond=None)[0]
        for _ in range(8):
            r = np.hypot(tx - X @ cx, ty - X @ cy) / s_f
            w = np.sqrt(np.where(r <= 1.345, 1.0, 1.345 / np.maximum(r, 1e-9)))
            cx = np.linalg.lstsq(X * w[:, None], tx * w, rcond=None)[0]
            cy = np.linalg.lstsq(X * w[:, None], ty * w, rcond=None)[0]
        r = np.hypot(tx - X @ cx, ty - X @ cy) / s_f
        rho = np.where(r <= 1.345, 0.5 * r ** 2, 1.345 * r - 0.5 * 1.345 ** 2)
        cost = float(rho.sum()) / A_f + 0.5 * 2 * X.shape[1] * math.log(n_eff)
        if best is None or cost < best[0]:
            best = (cost, affine, cx, cy)
    _, affine, cx, cy = best
    XX = [np.ones_like(U), U - uc, V - vc] if affine else [np.ones_like(U)]
    return U + sum(c * x for c, x in zip(cx, XX)), V + sum(c * x for c, x in zip(cy, XX))


def chroma(rgb, m):
    px = rgb[m].astype(np.float64) + 1
    return (px[:, :2] / px.sum(1, keepdims=True)).mean(0), px.sum(1).mean()


SAVE = '--save' in sys.argv
_SD = [a.split('=', 1)[1] for a in sys.argv if a.startswith('--savedir=')]
SAVE_DIR = ROOT / _SD[0] if _SD else ROOT / ('samples/design_032/remaining_failures_split' if '--split' in sys.argv else 'samples/design_032/remaining_failures_samcand_floorpx' if '--floorpx' in sys.argv else 'samples/design_032/remaining_failures_samcand' if '--samcand' in sys.argv else 'samples/design_032/remaining_failures_v3' if '--v3dir' in sys.argv else 'samples/design_032/remaining_failures_v2' if '--v2dir' in sys.argv else 'samples/design_032/remaining_failures')


def save_failure(world, k, rgb, Mk, out, t, D=None, cues=(), lab=None):
    """Crop around the target: the frame, SAM 2's mask, the completed mask; white = true outline."""
    SAVE_DIR.mkdir(parents=True, exist_ok=True)
    def sc(m):
        return (m & t).sum() / t.sum(), (m & ~t).sum() / max(1, m.sum())
    ys, xs = np.nonzero(t | Mk | out)
    half = int(max(np.ptp(ys), np.ptp(xs)) * 0.7) + 25
    cy, cx = int(ys.mean()), int(xs.mean())
    y0, y1, x0, x1 = max(0, cy - half), min(IMG_H, cy + half), max(0, cx - half), min(IMG_W, cx + half)
    base = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    cs, _ = cv2.findContours(t.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    tiles = []
    listed = sorted(cues, key=lambda c: (not c['joined'], -c['px']))[:8]  # joined ones first
    PAL = [(0, 255, 255), (255, 128, 0), (0, 165, 255), (255, 255, 255), (180, 105, 255), (0, 255, 0), (255, 0, 0), (128, 128, 255)]
    panels = [('frame', None), ('SAM 2 alone', Mk), ('SAM 2 + three cues', out)]
    if lab is not None:
        panels.append(('SAM 2 candidates listed below, filled' if SAMCAND else 'regions (each filled; numbered = listed below)', 'regions'))
    if D is not None:
        panels.append(('depth (network, upright; brighter = nearer)', 'depth'))
    for title, m in panels:
        img = base.copy()
        if isinstance(m, str) and m == 'regions':
            rng_ = np.random.default_rng(1)
            pal = rng_.integers(60, 230, (int(lab.max()) + 1, 3)).astype(np.uint8)
            if SAMCAND:  # show the candidates actually judged: each SAM 2 answer, filled
                img = np.full(base.shape, 40, np.uint8)
                for i_, c_ in enumerate(listed):
                    img[c_['mask']] = pal[(i_ * 7919) % len(pal)]
            else:
                img = pal[lab].copy()
            img[Mk] = (img[Mk] * 0.3 + np.array([255, 255, 0]) * 0.7).astype(np.uint8)  # SAM 2's mask: cyan
            stripes = ((np.add.outer(np.arange(IMG_H), np.arange(IMG_W)) // 4) % 2).astype(bool)
            for c_ in listed:
                if c_.get('why'):
                    img[c_['mask'] & stripes] = (90, 90, 90)  # excluded: grey stripes
            m = None
        elif isinstance(m, str):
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
        if title == 'SAM 2 + three cues':
            for i_, c_ in enumerate(listed):
                cc, _ = cv2.findContours(c_['mask'].astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
                cv2.drawContours(img, cc, -1, PAL[i_], 1)
        crop = img[y0:y1, x0:x1]
        s_ = 300 / max(crop.shape[:2])
        crop = cv2.resize(crop, (int(crop.shape[1] * s_), int(crop.shape[0] * s_)), interpolation=cv2.INTER_NEAREST)
        canvas = np.zeros((300, 300, 3), np.uint8)
        canvas[:crop.shape[0], :crop.shape[1]] = crop[:300, :300]
        if title.startswith('regions') or title == 'SAM 2 + three cues':
            for i_, c_ in enumerate(listed):
                ys_, xs_ = np.nonzero(c_['mask'][y0:y1, x0:x1])
                if len(xs_) == 0:
                    continue
                j = len(xs_) // 2  # a pixel of the region (its centroid may lie outside it)
                px_, py_ = int(xs_[j] * s_), int(ys_[j] * s_)
                cv2.putText(canvas, f'#{i_ + 1}', (px_ - 8, py_ + 5), 0, 0.5, (0, 0, 0), 3)
                cv2.putText(canvas, f'#{i_ + 1}', (px_ - 8, py_ + 5), 0, 0.5, PAL[i_], 1)
        head = np.zeros((36, 300, 3), np.uint8)
        cv2.putText(head, f'{world} f{k}: {title}', (4, 14), 0, 0.4, (255, 255, 255), 1)
        if m is not None:
            c, e = sc(m)
            cv2.putText(head, f'cover {c:.2f}  extra {e:.2f}', (4, 30), 0, 0.4, (200, 200, 200), 1)
        tiles.append(np.vstack([head, canvas]))
    W = 300 * len(tiles)
    names = ['yellow', 'blue', 'orange', 'white', 'pink', 'green', 'dark blue', 'light red']
    lines = ['white line: true outline   cyan: right   red: chosen, not the target   magenta: target, not chosen   (regions panel: cyan = SAM 2 mask, grey stripes = excluded)',
             'candidate regions next to SAM 2\'s mask, outlined and numbered in the third panel (positive = same object):',
             '  #  outline colour   size (share that is target, truth): depth + motion + colour = sum -> joined?']
    if not listed:
        lines.append('  (no candidate region touched the mask in this frame)')
    for i_, c in enumerate(listed):
        if c.get('why'):
            lines.append(f"  #{i_ + 1} {names[i_]:9s} {c['px']:5d} px ({100 * c['true']:.0f}% target): not judged - {c['why']}")
        else:
            lines.append(f"  #{i_ + 1} {names[i_]:9s} {c['px']:5d} px ({100 * c['true']:.0f}% target): depth {c['d']:+7.1f}  motion {c['m']:+7.1f}  colour {c['c']:+7.1f}  = {c['d'] + c['m'] + c['c']:+7.1f} -> {'JOINED' if c['joined'] else 'no'}")
    leg = np.zeros((10 + 16 * len(lines), W, 3), np.uint8)
    for i, t_ in enumerate(lines):
        cv2.putText(leg, t_, (4, 14 + 16 * i), 0, 0.38, (220, 220, 220), 1)
    cv2.imwrite(str(SAVE_DIR / f'{world}_f{k:03d}.png'), np.vstack([np.hstack(tiles), leg]))


SAMCAND = '--samcand' in sys.argv
FLOORPX = '--floorpx' in sys.argv
SPLIT = '--split' in sys.argv
SAVEMASKS = '--savemasks' in sys.argv
_SAM = {}


def sam_candidates(rgb, Mk):
    import torch
    import sam2_cpu_cc  # noqa: F401
    import sam_parts_check as SPC
    if not _SAM:
        from sam2.build_sam import build_sam2
        from sam2.sam2_image_predictor import SAM2ImagePredictor
        torch.set_num_threads(4)
        _SAM['p'] = SAM2ImagePredictor(build_sam2(SPC.CFG, str(SPC.CKPT), device='cpu'), max_hole_area=8, max_sprinkle_area=8)
    pred = _SAM['p']
    with torch.inference_mode():
        pred.set_image(np.ascontiguousarray(rgb))
    cs, _ = cv2.findContours(Mk.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    c = max(cs, key=len)[:, 0]
    dout = cv2.distanceTransform((~Mk).astype(np.uint8), cv2.DIST_L2, 3)
    gy, gx = np.gradient(cv2.GaussianBlur(dout, (5, 5), 0))
    groups = []
    for i in range(0, len(c), SPC.STEP):
        x, y = c[i]
        n = np.array([gx[y, x], gy[y, x]])
        n = n / max(np.linalg.norm(n), 1e-6)
        px, py = int(round(x + SPC.OFFSET * n[0])), int(round(y + SPC.OFFSET * n[1]))
        if not (0 <= px < IMG_W and 0 <= py < IMG_H) or Mk[py, px]:
            continue
        with torch.inference_mode():
            masks, _, _ = pred.predict(point_coords=np.array([[px, py]], np.float32), point_labels=np.array([1]), multimask_output=True)
        for m in masks.astype(bool):
            new = m & ~Mk
            if new.sum() < 10:
                continue
            if not any((g & new).sum() / (g | new).sum() >= 0.9 for g in groups):
                groups.append(new)
    return groups


DIAG = '--diag' in sys.argv
TOL = 3  # px of the true outline the user allows either way


def diag(world, k, out, t, cues, floor, Mk):
    """Scoring only: where do the eye-level errors come from? Missed = true pixels more than TOL px inside
    the true outline not chosen; far = chosen pixels more than TOL px outside it."""
    din = cv2.distanceTransform(t.astype(np.uint8), cv2.DIST_L2, 3)
    dot = cv2.distanceTransform((~t).astype(np.uint8), cv2.DIST_L2, 3)
    miss = t & ~out & (din > TOL)
    far = out & ~t & (dot > TOL)
    if not miss.any() and not far.any():
        return
    parts = []
    left = miss.copy()
    for i, c in enumerate(cues):
        m = c['mask']
        a = int((left & m).sum())
        if a:
            how = ('joined, removed as floor px' if c['joined'] else f"not joined ({c.get('why', 'cues')} d{c['d']:+.1f} m{c['m']:+.1f} c{c['c']:+.1f})")
            parts.append(f'{a}px in cand#{i} [{c["px"]}px, {100 * c["true"]:.0f}% true] {how}')
            left &= ~m
    if left.any():
        parts.append(f'{int(left.sum())}px in no candidate ({int((left & floor).sum())} of them floor-plane)')
    for i, c in enumerate(cues):
        a = int((far & c['mask']).sum())
        if a and c['joined']:
            parts.append(f'FAR {a}px from cand#{i} [{c["px"]}px, {100 * c["true"]:.0f}% true] d{c["d"]:+.1f} m{c["m"]:+.1f} c{c["c"]:+.1f}')
    a = int((far & Mk).sum())
    if a:
        parts.append(f'FAR {a}px already in SAM 2 mask')
    print(f'   {world} f{k}: miss {int(miss.sum())} far {int(far.sum())}: ' + '; '.join(parts), flush=True)


ONLY = {int(x) for a in sys.argv if a.startswith('--frames=') for x in a.split('=')[1].split(',')}


def evaluate(world):
    d = np.load(ROOT / f'data/seq029/{world}_s{V1.SEEDS[world]}.npz')
    inp = Inputs(d, world)
    Dall = np.load(ROOT / f'data/seq029/depth_{world}.npy')
    S = np.load(ROOT / f'debug/design_031/sam2_{world}.npz')['masks']
    rf = np.load(ROOT / f'data/seq029/raft_{world}.npz')
    tg = int(d['target_geom'])
    K = d['K']
    V, U = np.mgrid[0:IMG_H, 0:IMG_W].astype(np.float64)
    stats = dict(n=0, sam_ok=0, new_ok=0, better=0, worse=0)
    final = np.zeros(S.shape, bool)  # the completed mask of every frame (SAM 2's own where nothing was judged)
    final[:] = S
    for k in range(1, Dall.shape[0]):
        if ONLY and k not in ONLY:
            continue
        t = (d['seg_id'][k] == tg) & (d['seg_type'][k] == 5)
        Mk = S[k]
        if Mk.sum() < 30:  # nothing to complete (SAM 2's own output only; truth never gates)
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
        pred_x, pred_y = mask_motion(fx, fy, U, V, Mk, s_f, A_f)
        # depth roughness of M and the frame's range
        din = cv2.distanceTransform(Mk.astype(np.uint8), cv2.DIST_L2, 3)
        inner = Mk & (din >= 3)
        s_d = 1.4826 * float(np.median(np.abs(D[inner] - np.median(D[inner])))) + 1e-6 if inner.sum() > 20 else 1e-3
        rng_d = max(float(np.ptp(D)), 1e-6)
        sigma = float(np.median(np.abs(rgb.astype(np.float32)[1:] - rgb.astype(np.float32)[:-1]))) / 0.6745 / math.sqrt(2)
        cM, bM = chroma(rgb, Mk)
        # candidate regions
        # candidates: colour regions split where the depth jumps (a dark face next to a floor of nearly the
        # same colour has no colour edge but a depth edge); each (colour region, depth region) piece
        # thresholds from the noise measured against the previous frame carried by the camera (review 032:
        # the raw previous frame put the camera's motion into the noise estimate)
        prev_w = cv2.remap(np.asarray(d['noisy'][k - 1], np.uint8), bsx.astype(np.float32), bsy.astype(np.float32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        lab_c = M_.regions(rgb, M_.edge_thresholds(rgb, prev_w))
        lab_d = DCC.depth_segments(D)
        _, lab = np.unique(lab_c.astype(np.int64) * (lab_d.max() + 1) + lab_d, return_inverse=True)
        lab = lab.reshape(lab_c.shape)
        radius = math.sqrt(Mk.sum() / math.pi)
        dout = cv2.distanceTransform((~Mk).astype(np.uint8), cv2.DIST_L2, 3)
        ring = (~Mk) & (dout <= 2)
        near = (~Mk) & (dout <= radius)
        out = Mk.copy()
        cues = []
        pieces = []
        if SAMCAND:
            # candidates = SAM 2's own answers to points just outside its mask (every 10 px along the outline,
            # 4 px out, three levels each), the part outside the mask, merged when they overlap >= 90 % (IoU)
            cand = sam_candidates(rgb, Mk)
            if SPLIT:
                # cut each SAM 2 answer by the colour / depth regions: SAM 2 places the face's border well but
                # may join the face to a neighbour; the colour / depth regions separate neighbours but may join a
                # face to a floor of its colour. Each piece of the intersection is judged on its own.
                split = []
                for P in cand:
                    if (P & floor).sum() > P.sum() / 2 or not (P & ring).any():
                        split.append(P)  # excluded as a whole below anyway: not worth cutting
                        continue
                    for r in np.unique(lab[P & ring]):  # only the pieces that touch the mask can join
                        Q = P & (lab == r)
                        if Q.sum() >= 10 and not any((Q & q).sum() / (Q | q).sum() >= 0.9 for q in split):
                            split.append(Q)
                cand = split
            for P in cand:
                if (P & floor).sum() > P.sum() / 2:
                    cues.append(dict(px=int(P.sum()), true=float((P & t).sum() / max(P.sum(), 1)), d=0, m=0, c=0, joined=False, mask=P, why='mostly floor plane'))
                elif not (P & ring).any():
                    cues.append(dict(px=int(P.sum()), true=float((P & t).sum() / max(P.sum(), 1)), d=0, m=0, c=0, joined=False, mask=P, why='not touching the mask'))
                else:
                    pieces.append(P)
            lab_iter = []
        else:
            lab_iter = np.unique(lab[ring])
        for r in lab_iter:
            Rr = (lab == r) & ~Mk
            if not (Rr & ring).any():
                continue
            if (Rr & ~near).sum() > Rr.sum() / 2 or (Rr & floor).sum() > Rr.sum() / 2:
                # a region that is mostly floor or reaches far away (a dark face with no colour edge to
                # the floor): its part off the floor plane, near the mask and touching it, is the candidate
                sub = Rr & ~floor & near
                n_, cc = cv2.connectedComponents(sub.astype(np.uint8), connectivity=8)
                for j in range(1, n_):
                    P = cc == j
                    if (P & ring).any():
                        pieces.append(P)
                    else:
                        cues.append(dict(px=int(P.sum()), true=float((P & t).sum() / max(P.sum(), 1)), d=0, m=0, c=0, joined=False, mask=P, why='not touching the mask'))
                cues.append(dict(px=int((Rr & (floor | ~near)).sum()), true=float((Rr & (floor | ~near) & t).sum() / max((Rr & (floor | ~near)).sum(), 1)), d=0, m=0, c=0, joined=False, mask=Rr & (floor | ~near), why='floor plane / beyond the object\'s radius'))
            else:
                pieces.append(Rr)
        for Rr in pieces:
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
            e_o = ((fx - pred_x) ** 2 + (fy - pred_y) ** 2)[ok]
            e_b = (rbx ** 2 + rby ** 2)[ok]
            l_motion = float((e_b - e_o).sum()) / (2 * s_f ** 2) / A_f
            # colour
            cR, bR = chroma(rgb, Rr)
            sc = sigma / max(min(bM, bR), 1) / math.sqrt(max(min(Rr.sum(), Mk.sum()) / 3.9 ** 2, 1)) * math.sqrt(2) + 0.005
            l_colour = (-0.5 * float(((cR - cM) ** 2).sum()) / sc ** 2 - math.log(2 * math.pi * sc ** 2)) + math.log(0.25)
            joined = l_depth + l_motion + l_colour > 0
            cues.append(dict(px=int(Rr.sum()), true=float((Rr & t).sum() / max(Rr.sum(), 1)), d=l_depth, m=l_motion, c=l_colour, joined=joined, mask=Rr))
            if joined:
                # the floor never joins, pixel by pixel: a candidate may hold the object's shadow next to its face
                out |= Rr & ~floor if FLOORPX else Rr
        final[k] = out
        if t.sum() <= 50:  # scoring only from here on: truth scores, never decides
            continue
        if DIAG:
            diag(world, k, out, t, cues, floor, Mk)
        def ok_(m):
            return (m & t).sum() / t.sum() >= 0.9 and (m & ~t).sum() / max(1, m.sum()) <= 0.1
        a, b = ok_(Mk), ok_(out)
        if SAVE and (not b or ONLY):
            save_failure(world, k, rgb, Mk, out, t, D, cues, lab)
        if ONLY and not b:
            c_, e_ = (out & t).sum() / t.sum(), (out & ~t).sum() / max(1, out.sum())
            print(f'   still failing: {world} f{k}: cover {c_:.2f} extra {e_:.2f}', flush=True)
        stats['n'] += 1
        stats['sam_ok'] += a
        stats['new_ok'] += b
        stats['better'] += (not a) and b
        stats['worse'] += a and (not b)
    if SAVEMASKS:
        tag = next((a.split('=', 1)[1] for a in sys.argv if a.startswith('--tag=')), '')
        np.savez_compressed(ROOT / f'debug/design_032/final{tag}_{world}.npz', masks=final)
    print(f"{world:22s} frames {stats['n']}: SAM 2 alone ok {stats['sam_ok']}, with three cues ok {stats['new_ok']} (fixed {stats['better']}, broke {stats['worse']})", flush=True)


if __name__ == '__main__':
    for w in [a for a in sys.argv[1:] if not a.startswith('--')]:
        evaluate(w)
